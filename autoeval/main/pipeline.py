from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autoeval.common.json_utils import read_json, to_jsonable, write_json
from autoeval.common.verbose import VerboseConsole
from autoeval.data.benchmark_loader import BenchmarkRow
from autoeval.data.scene_graph_loader import load_scene_graph
from autoeval.experts.fallback_gpt_expert import GPTFallbackVisionExpert
from autoeval.experts.registry import (
    VisualExpertRuntimeConfig,
    build_default_visual_expert_registry,
)
from autoeval.llm.gpt_client import GPTClientConfig, RepoGPTClient
from autoeval.scoring.aggregator import ScoreAggregator
from autoeval.scoring.report import ReportBuilder
from autoeval.scoring.textual_adjudicator import TextualAdjudicator
from autoeval.stage1.holistic_reviewer import HolisticReviewer
from autoeval.stage1.target_proposer import TargetProposer
from autoeval.stage2.planner import TargetPlanner
from autoeval.stage2.target_controller import BoundedTargetController, ControllerBudgets
from autoeval.stage1.schemas import HolisticReview, TargetVerificationResult, ToolTrace, VerificationTarget
from prompts.aggregate.textual_human_prompt_variants import DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT
from prompts.stage1.target_proposal import DEFAULT_STAGE1_TARGET_PROPOSAL_PROMPT_VARIANT
from prompts.stage2.planner import DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT


DEFAULT_ARTIFACT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SCENE_GRAPH_DIR = str(DEFAULT_ARTIFACT_ROOT / "examples" / "smoke_eval" / "scene_graphs")
DEFAULT_MAIN_MAX_OUTPUT_TOKENS = 10000
DEFAULT_EXPERT_MAX_OUTPUT_TOKENS = 10000
DEFAULT_ADJUDICATION_MAX_OUTPUT_TOKENS = 1800


@dataclass
class PipelineConfig:
    output_root: str = "outputs/holistic_counterfactual_eval"
    expert_config_path: str = ""
    max_targets: int = 6
    verbose: bool = False
    main_model_version: str = "gpt5.4"
    planner_model_version: str | None = None
    expert_fallback_model_version: str = "gpt5.2"
    adjudication_model_version: str | None = None
    enable_textual_adjudication: bool = False
    textual_human_prompt_variant: str = DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT
    stage1_target_prompt_variant: str = DEFAULT_STAGE1_TARGET_PROPOSAL_PROMPT_VARIANT
    stage2_planner_prompt_variant: str = DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT
    credential_name: str = "default"
    controller_budgets: ControllerBudgets = field(default_factory=ControllerBudgets)
    visual_expert_runtime: VisualExpertRuntimeConfig = field(default_factory=VisualExpertRuntimeConfig)


@dataclass
class PipelineArtifacts:
    scene_graph_path: str
    output_dir: str
    report: dict[str, Any]


class HolisticTargetEvaluationPipeline:
    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()
        self.console = VerboseConsole(self.config.verbose)
        planner_model_version = self.config.planner_model_version or self.config.main_model_version

        self.main_client = RepoGPTClient(
            GPTClientConfig(
                model_version=self.config.main_model_version,
                credential_name=self.config.credential_name,
                max_output_tokens=DEFAULT_MAIN_MAX_OUTPUT_TOKENS,
                max_attempts=5,
                retry_backoff_seconds=1.0,
            )
        )
        self.planner_client = RepoGPTClient(
            GPTClientConfig(
                model_version=planner_model_version,
                credential_name=self.config.credential_name,
                max_output_tokens=DEFAULT_MAIN_MAX_OUTPUT_TOKENS,
                max_attempts=5,
                retry_backoff_seconds=1.0,
            )
        )
        self.expert_client = RepoGPTClient(
            GPTClientConfig(
                model_version=self.config.expert_fallback_model_version,
                credential_name=self.config.credential_name,
                max_output_tokens=DEFAULT_EXPERT_MAX_OUTPUT_TOKENS,
                max_attempts=5,
                retry_backoff_seconds=1.0,
            )
        )
        self.holistic_reviewer = HolisticReviewer(self.main_client)
        self.target_proposer = TargetProposer(
            self.main_client,
            max_targets=self.config.max_targets,
            prompt_variant=self.config.stage1_target_prompt_variant,
        )
        fallback_expert = GPTFallbackVisionExpert(self.expert_client)
        self.visual_expert_registry = build_default_visual_expert_registry(
            fallback_expert=fallback_expert,
            runtime_config=self.config.visual_expert_runtime,
        )
        self.controller = BoundedTargetController(
            expert_registry=self.visual_expert_registry,
            planner=TargetPlanner(
                self.planner_client,
                expert_registry=self.visual_expert_registry,
                runtime_config=self.config.visual_expert_runtime,
                prompt_variant=self.config.stage2_planner_prompt_variant,
            ),
            budgets=self.config.controller_budgets,
            runtime_config=self.config.visual_expert_runtime,
            logger=self.console,
        )
        self.scorer = ScoreAggregator()
        self.report_builder = ReportBuilder()
        self.adjudication_client = RepoGPTClient(
            GPTClientConfig(
                model_version=self.config.adjudication_model_version or self.config.main_model_version,
                credential_name=self.config.credential_name,
                max_output_tokens=DEFAULT_ADJUDICATION_MAX_OUTPUT_TOKENS,
                max_attempts=5,
                retry_backoff_seconds=1.0,
            )
        )
        self.textual_adjudicator = (
            TextualAdjudicator(
                self.adjudication_client,
                max_output_tokens=DEFAULT_ADJUDICATION_MAX_OUTPUT_TOKENS,
                human_prompt_variant=self.config.textual_human_prompt_variant,
            )
            if self.config.enable_textual_adjudication
            else None
        )

    def run(
        self,
        *,
        scene_graph_path: str,
        image_ref: str,
        benchmark_row: BenchmarkRow | None = None,
    ) -> PipelineArtifacts:
        stage1_payload = self.run_stage1(
            scene_graph_path=scene_graph_path,
            image_ref=image_ref,
            benchmark_row=benchmark_row,
        )
        for index, target in enumerate(stage1_payload["selected_targets"], start=1):
            self.run_stage2_target(
                scene_graph_path=scene_graph_path,
                image_ref=image_ref,
                benchmark_row=benchmark_row,
                target_id=target.target_id,
                target_order=index,
                treat_timeout_as_error=False,
            )
        report = self.run_aggregate(
            scene_graph_path=scene_graph_path,
            image_ref=image_ref,
            benchmark_row=benchmark_row,
        )
        output_dir = Path(stage1_payload["output_dir"])
        scene_graph = stage1_payload["scene_graph"]
        case_label = self._case_label(scene_graph.graph_id, benchmark_row)
        self.console.case_end(case_label=case_label, final_score=float(report["final_score"]), verdict=str(report["summary_verdict"]))
        return PipelineArtifacts(scene_graph_path=scene_graph_path, output_dir=str(output_dir), report=report)

    def run_many(self, *, scene_graph_paths: list[str], image_refs: list[str]) -> list[PipelineArtifacts]:
        artifacts: list[PipelineArtifacts] = []
        for scene_graph_path, image_ref in zip(scene_graph_paths, image_refs):
            artifacts.append(self.run(scene_graph_path=scene_graph_path, image_ref=image_ref))
        return artifacts

    def run_stage1(
        self,
        *,
        scene_graph_path: str,
        image_ref: str,
        benchmark_row: BenchmarkRow | None = None,
    ) -> dict[str, Any]:
        scene_graph = load_scene_graph(scene_graph_path)
        output_dir = self._case_output_dir(scene_graph.graph_id, benchmark_row)
        output_dir.mkdir(parents=True, exist_ok=True)
        case_label = self._case_label(scene_graph.graph_id, benchmark_row)
        self.console.case_start(case_label=case_label, scene_graph_path=scene_graph_path, image_ref=image_ref)

        stage1_review = self.holistic_reviewer.review(scene_graph=scene_graph, image_path=image_ref)
        write_json(output_dir / "stage1_holistic_review.json", self._serialize_review_for_disk(stage1_review))
        self.console.stage1_review(stage1_review)

        proposal_bundle = self.target_proposer.propose(scene_graph=scene_graph, holistic_review=stage1_review)
        selected_targets = proposal_bundle["selected_targets"]
        skipped_targets = proposal_bundle["skipped_targets"]
        self.console.stage1_targets(selected_targets=selected_targets, skipped_targets=skipped_targets)
        write_json(
            output_dir / "stage1_targets.json",
            self._serialize_stage1_targets_payload(
                selected_targets=selected_targets,
                skipped_targets=skipped_targets,
                coverage_audit=proposal_bundle["coverage_audit"],
                metadata=proposal_bundle["metadata"],
            ),
        )
        artifact_tmp_dir = output_dir / "tmp"
        artifact_tmp_dir.mkdir(parents=True, exist_ok=True)
        return {
            "scene_graph": scene_graph,
            "stage1_review": stage1_review,
            "selected_targets": selected_targets,
            "skipped_targets": skipped_targets,
            "coverage_audit": proposal_bundle["coverage_audit"],
            "metadata": proposal_bundle["metadata"],
            "output_dir": str(output_dir),
        }

    def run_stage2_target(
        self,
        *,
        scene_graph_path: str,
        image_ref: str,
        benchmark_row: BenchmarkRow | None,
        target_id: str,
        target_order: int | None = None,
        treat_timeout_as_error: bool = True,
    ) -> dict[str, Any]:
        loaded = self.load_stage1_artifacts(
            scene_graph_path=scene_graph_path,
            image_ref=image_ref,
            benchmark_row=benchmark_row,
        )
        scene_graph = loaded["scene_graph"]
        output_dir = Path(loaded["output_dir"])
        stage1_review = loaded["stage1_review"]
        selected_targets = loaded["selected_targets"]
        target = next((item for item in selected_targets if item.target_id == target_id), None)
        if target is None:
            raise KeyError(f"Target {target_id!r} not found in Stage 1 selected targets.")
        resolved_target_order = target_order if target_order is not None else (selected_targets.index(target) + 1)
        artifact_tmp_dir = output_dir / "tmp"
        artifact_tmp_dir.mkdir(parents=True, exist_ok=True)
        result = self.controller.verify_target(
            scene_graph=scene_graph,
            image_path=image_ref,
            stage1_review=stage1_review,
            target=target,
            artifact_dir=artifact_tmp_dir,
        )
        envelope: dict[str, Any] = {
            "is_error": False,
            "retryable": False,
            "target_id": target_id,
            "target_order": int(resolved_target_order),
            "result": result,
        }
        if treat_timeout_as_error and result.timed_out:
            envelope = {
                "is_error": True,
                "retryable": True,
                "target_id": target_id,
                "target_order": int(resolved_target_order),
                "error": (
                    f"RuntimeError: Stage 2 target verification exceeded "
                    f"max_target_seconds={int(self.config.controller_budgets.max_target_seconds)}."
                ),
                "timeout_scope": "target",
                "result": result,
            }
        write_json(
            self._stage2_target_result_path(output_dir=output_dir, target_id=target_id),
            self._serialize_stage2_target_envelope(envelope),
        )
        return envelope

    def write_stage2_target_error(
        self,
        *,
        scene_graph_path: str,
        image_ref: str,
        benchmark_row: BenchmarkRow | None,
        target_id: str,
        target_order: int | None,
        error: Exception,
        retryable: bool = True,
        timeout_scope: str = "",
    ) -> dict[str, Any]:
        loaded = self.load_stage1_artifacts(
            scene_graph_path=scene_graph_path,
            image_ref=image_ref,
            benchmark_row=benchmark_row,
        )
        output_dir = Path(loaded["output_dir"])
        selected_targets = loaded["selected_targets"]
        resolved_target_order = target_order
        if resolved_target_order is None:
            for index, candidate in enumerate(selected_targets, start=1):
                if candidate.target_id == target_id:
                    resolved_target_order = index
                    break
        envelope = {
            "is_error": True,
            "retryable": bool(retryable),
            "target_id": target_id,
            "target_order": int(resolved_target_order or 0),
            "error": f"{type(error).__name__}: {error}",
        }
        if timeout_scope:
            envelope["timeout_scope"] = timeout_scope
        write_json(self._stage2_target_result_path(output_dir=output_dir, target_id=target_id), envelope)
        return envelope

    def run_aggregate(
        self,
        *,
        scene_graph_path: str,
        image_ref: str,
        benchmark_row: BenchmarkRow | None,
    ) -> dict[str, Any]:
        loaded = self.load_stage1_artifacts(
            scene_graph_path=scene_graph_path,
            image_ref=image_ref,
            benchmark_row=benchmark_row,
        )
        scene_graph = loaded["scene_graph"]
        output_dir = Path(loaded["output_dir"])
        stage1_review = loaded["stage1_review"]
        selected_targets = loaded["selected_targets"]
        skipped_targets = loaded["skipped_targets"]
        stage1_metadata = loaded.get("metadata", {})

        target_results: list[TargetVerificationResult] = []
        missing_or_error_targets: list[dict[str, Any]] = []
        for index, target in enumerate(selected_targets, start=1):
            target_payload = self._load_stage2_target_envelope(output_dir=output_dir, target_id=target.target_id)
            if not isinstance(target_payload, dict):
                missing_or_error_targets.append(
                    {"target_id": target.target_id, "target_order": index, "reason": "missing_stage2_target_result"}
                )
                continue
            if bool(target_payload.get("is_error")):
                missing_or_error_targets.append(
                    {
                        "target_id": target.target_id,
                        "target_order": int(target_payload.get("target_order", index)),
                        "reason": "stage2_target_error",
                        "error": str(target_payload.get("error", "")),
                        "timeout_scope": str(target_payload.get("timeout_scope", "")),
                    }
                )
                continue
            result = self._coerce_target_result(target_payload.get("result"))
            if result is None:
                missing_or_error_targets.append(
                    {
                        "target_id": target.target_id,
                        "target_order": int(target_payload.get("target_order", index)),
                        "reason": "invalid_stage2_target_result",
                    }
                )
                continue
            target_results.append(result)

        write_json(output_dir / "stage2_target_results.partial.json", self._serialize_target_results_for_disk(target_results))
        if missing_or_error_targets:
            final_report_path = output_dir / "final_report.json"
            assembled_results_path = output_dir / "stage2_target_results.json"
            if final_report_path.exists():
                final_report_path.unlink()
            if assembled_results_path.exists():
                assembled_results_path.unlink()
            raise RuntimeError(
                "Aggregate requires all selected targets to complete successfully. "
                f"unresolved={missing_or_error_targets}"
            )

        target_results.sort(
            key=lambda item: self._target_order_for_result(
                result=item,
                selected_targets=selected_targets,
            )
        )
        write_json(output_dir / "stage2_target_results.json", self._serialize_target_results_for_disk(target_results))
        metadata = self._metadata(scene_graph_path=scene_graph_path, image_ref=image_ref, benchmark_row=benchmark_row)
        metadata["stage1_targeting"] = to_jsonable(stage1_metadata)
        scores = self.scorer.aggregate(
            stage1_review=stage1_review,
            selected_targets=selected_targets,
            target_results=target_results,
            stage1_metadata=stage1_metadata,
        )
        textual_adjudication = None
        if self.textual_adjudicator is not None:
            textual_adjudication = self.textual_adjudicator.adjudicate(
                case_label=self._case_label(scene_graph.graph_id, benchmark_row),
                benchmark_row=benchmark_row,
                stage1_review=stage1_review,
                selected_targets=selected_targets,
                target_results=target_results,
                aggregate_scores=scores,
                stage1_metadata=stage1_metadata,
            )
        report = self.report_builder.build(
            metadata=metadata,
            stage1_review=stage1_review,
            selected_targets=selected_targets,
            skipped_targets=skipped_targets,
            target_results=target_results,
            scores=scores,
            textual_adjudication=textual_adjudication,
        )
        write_json(output_dir / "final_report.json", self._serialize_report_for_disk(report))
        return report

    def load_stage1_artifacts(
        self,
        *,
        scene_graph_path: str,
        image_ref: str,
        benchmark_row: BenchmarkRow | None,
    ) -> dict[str, Any]:
        scene_graph = load_scene_graph(scene_graph_path)
        output_dir = self._case_output_dir(scene_graph.graph_id, benchmark_row)
        review_payload = read_json(output_dir / "stage1_holistic_review.json")
        targets_payload = read_json(output_dir / "stage1_targets.json")
        if not isinstance(review_payload, dict):
            raise RuntimeError("Invalid stage1_holistic_review.json payload.")
        if not isinstance(targets_payload, dict):
            raise RuntimeError("Invalid stage1_targets.json payload.")
        stage1_review = self._coerce_holistic_review(review_payload)
        selected_targets = [
            target
            for item in targets_payload.get("selected_targets", [])
            if (target := self._coerce_target(item)) is not None
        ]
        skipped_targets = [
            target
            for item in targets_payload.get("skipped_targets", [])
            if (target := self._coerce_target(item)) is not None
        ]
        return {
            "scene_graph": scene_graph,
            "image_ref": image_ref,
            "output_dir": str(output_dir),
            "stage1_review": stage1_review,
            "selected_targets": selected_targets,
            "skipped_targets": skipped_targets,
            "coverage_audit": targets_payload.get("coverage_audit", {}),
            "metadata": targets_payload.get("metadata", {}),
        }

    def _case_output_dir(self, graph_id: str, benchmark_row: BenchmarkRow | None) -> Path:
        root = Path(self.config.output_root)
        if benchmark_row is None:
            return root / graph_id
        return root / f"{benchmark_row.testcase_id}__{benchmark_row.row_id}"

    def _case_label(self, graph_id: str, benchmark_row: BenchmarkRow | None) -> str:
        if benchmark_row is None:
            return graph_id
        return f"{benchmark_row.testcase_id}__{benchmark_row.row_id}"

    def _metadata(self, *, scene_graph_path: str, image_ref: str, benchmark_row: BenchmarkRow | None) -> dict[str, Any]:
        metadata = {
            "scene_graph_path": scene_graph_path,
            "image_ref": image_ref,
            "expert_config_path": self.config.expert_config_path,
            "main_model": self.main_client.metadata(backend_type="pipeline_main"),
            "planner_model": self.planner_client.metadata(backend_type="pipeline_planner"),
            "expert_model": self.expert_client.metadata(fallback_used=False, backend_type="pipeline_expert_model"),
            "max_targets": self.config.max_targets,
            "controller_budgets": to_jsonable(self.config.controller_budgets),
            "visual_expert_runtime": to_jsonable(self.config.visual_expert_runtime),
            "active_visual_experts": self.visual_expert_registry.describe_active(),
        }
        if benchmark_row is not None:
            metadata["benchmark_row"] = to_jsonable(benchmark_row)
        return metadata

    def _stage2_target_result_path(self, *, output_dir: Path, target_id: str) -> Path:
        return output_dir / "stage2_targets" / f"{target_id}.json"

    def _load_stage2_target_envelope(self, *, output_dir: Path, target_id: str) -> dict[str, Any] | None:
        path = self._stage2_target_result_path(output_dir=output_dir, target_id=target_id)
        if not path.exists():
            return None
        payload = read_json(path)
        return payload if isinstance(payload, dict) else None

    def _target_order_for_result(
        self,
        *,
        result: TargetVerificationResult,
        selected_targets: list[VerificationTarget],
    ) -> int:
        for index, target in enumerate(selected_targets, start=1):
            if target.target_id == result.target_id:
                return index
        return len(selected_targets) + 1

    def _coerce_holistic_review(self, payload: Any) -> HolisticReview:
        if not isinstance(payload, dict):
            raise RuntimeError("Stage 1 holistic review payload must be a JSON object.")
        return HolisticReview(
            overall_alignment_label=str(payload.get("overall_alignment_label", "uncertain")),
            overall_alignment_score=float(payload.get("overall_alignment_score", 0.5)),
            overall_rationale=str(payload.get("overall_rationale", "")).strip(),
            major_matches=[str(item) for item in payload.get("major_matches", [])][:6],
            major_mismatches=[str(item) for item in payload.get("major_mismatches", [])][:6],
            suspicious_areas=[str(item) for item in payload.get("suspicious_areas", [])][:8],
            uncertain_areas=[str(item) for item in payload.get("uncertain_areas", [])][:8],
            backend=payload.get("backend") if isinstance(payload.get("backend"), dict) else {},
            raw_response=payload.get("raw_response") if isinstance(payload.get("raw_response"), dict) else {},
        )

    def _coerce_target(self, payload: Any) -> VerificationTarget | None:
        if not isinstance(payload, dict):
            return None
        expected_count = payload.get("expected_count")
        try:
            expected_count = int(expected_count) if expected_count is not None else None
        except (TypeError, ValueError):
            expected_count = None
        return VerificationTarget(
            target_id=str(payload.get("target_id", "")).strip(),
            summary=str(payload.get("summary", "")).strip(),
            target_type=str(payload.get("target_type", "supporting_detail")).strip(),
            polarity=str(payload.get("polarity", "NORMAL")).strip(),
            priority=str(payload.get("priority", "medium")).strip(),
            focality=str(payload.get("focality", "supporting")).strip(),
            evidence_role=str(payload.get("evidence_role", "supporting")).strip(),
            verification_scope=str(payload.get("verification_scope", "local")).strip(),
            context_anchor=str(payload.get("context_anchor", "")).strip(),
            graph_refs=[str(item) for item in payload.get("graph_refs", []) if str(item).strip()],
            anchor_refs=[str(item) for item in payload.get("anchor_refs", []) if str(item).strip()],
            strict_needed=bool(payload.get("strict_needed", True)),
            exactness_level=str(payload.get("exactness_level", "moderate")).strip(),
            stage1_status=str(payload.get("stage1_status", "uncertain")).strip(),
            verification_mode=str(payload.get("verification_mode", "semantic")).strip(),
            expected_count=expected_count,
            expected_text="" if payload.get("expected_text") is None else str(payload.get("expected_text", "")).strip(),
            rationale=str(payload.get("rationale", "")).strip(),
            contrastive_alternatives=[
                str(item) for item in payload.get("contrastive_alternatives", []) if str(item).strip()
            ],
            coverage_unit_ids=[str(item) for item in payload.get("coverage_unit_ids", []) if str(item).strip()],
            mandatory_reasons=[str(item) for item in payload.get("mandatory_reasons", []) if str(item).strip()],
            selected_for_stage2=bool(payload.get("selected_for_stage2", True)),
            backend=payload.get("backend") if isinstance(payload.get("backend"), dict) else {},
            raw_response=payload.get("raw_response") if isinstance(payload.get("raw_response"), dict) else {},
        )

    def _coerce_tool_trace(self, payload: Any) -> ToolTrace | None:
        if not isinstance(payload, dict):
            return None
        return ToolTrace(
            action=str(payload.get("action", "")).strip(),
            expert_name=str(payload.get("expert_name", "")).strip(),
            backend=payload.get("backend") if isinstance(payload.get("backend"), dict) else {},
            status=str(payload.get("status", "")).strip(),
            request=payload.get("request") if isinstance(payload.get("request"), dict) else {},
            response=payload.get("response") if isinstance(payload.get("response"), dict) else {},
        )

    def _coerce_target_result(self, payload: Any) -> TargetVerificationResult | None:
        if not isinstance(payload, dict):
            return None
        traces = [
            trace
            for item in payload.get("tool_traces", [])
            if (trace := self._coerce_tool_trace(item)) is not None
        ]
        return TargetVerificationResult(
            target_id=str(payload.get("target_id", "")).strip(),
            final_status=str(payload.get("final_status", "uncertain")).strip(),
            confidence=float(payload.get("confidence", 0.5)),
            rationale=str(payload.get("rationale", "")).strip(),
            correction_score=float(payload.get("correction_score", 0.0)),
            timed_out=bool(payload.get("timed_out", False)),
            termination_reason=str(payload.get("termination_reason", "")).strip(),
            elapsed_seconds=float(payload.get("elapsed_seconds", 0.0)),
            evidence_summary=[str(item) for item in payload.get("evidence_summary", []) if str(item)],
            tool_traces=traces,
            budgets_used=payload.get("budgets_used") if isinstance(payload.get("budgets_used"), dict) else {},
            coverage=float(payload.get("coverage", 0.0)),
            evidence_quality=str(payload.get("evidence_quality", "full_image_only")).strip(),
            evidence_sources=[str(item) for item in payload.get("evidence_sources", []) if str(item)],
            count_summary=payload.get("count_summary") if isinstance(payload.get("count_summary"), dict) else {},
            backend=payload.get("backend") if isinstance(payload.get("backend"), dict) else {},
            raw_response=payload.get("raw_response") if isinstance(payload.get("raw_response"), dict) else {},
        )

    def _serialize_stage1_targets_payload(
        self,
        *,
        selected_targets: list[VerificationTarget],
        skipped_targets: list[VerificationTarget],
        coverage_audit: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        if self.config.verbose:
            return {
                "selected_targets": selected_targets,
                "skipped_targets": skipped_targets,
                "coverage_audit": coverage_audit,
                "metadata": metadata,
            }
        return {
            "selected_targets": [self._serialize_target_for_disk(item) for item in selected_targets],
            "skipped_targets": [self._serialize_target_for_disk(item) for item in skipped_targets],
            "coverage_audit": to_jsonable(coverage_audit),
            "metadata": to_jsonable(metadata),
        }

    def _serialize_stage2_target_envelope(self, envelope: dict[str, Any]) -> dict[str, Any]:
        if self.config.verbose:
            return envelope
        payload = dict(envelope)
        result = payload.get("result")
        if isinstance(result, TargetVerificationResult):
            payload["result"] = self._serialize_target_result_for_disk(result)
        return payload

    def _serialize_target_results_for_disk(self, results: list[TargetVerificationResult]) -> list[Any]:
        if self.config.verbose:
            return results
        return [self._serialize_target_result_for_disk(item) for item in results]

    def _serialize_report_for_disk(self, report: dict[str, Any]) -> dict[str, Any]:
        if self.config.verbose:
            return report
        payload = dict(report)
        stage1_review = payload.get("stage1_review")
        if isinstance(stage1_review, dict):
            payload["stage1_review"] = self._compact_review_payload(stage1_review)
        payload["selected_targets"] = [
            self._compact_target_payload(item)
            for item in payload.get("selected_targets", [])
            if isinstance(item, dict)
        ]
        payload["skipped_targets"] = [
            self._compact_target_payload(item)
            for item in payload.get("skipped_targets", [])
            if isinstance(item, dict)
        ]
        payload["stage2_target_results"] = [
            self._compact_target_result_payload(item)
            for item in payload.get("stage2_target_results", [])
            if isinstance(item, dict)
        ]
        textual_adjudication = payload.get("textual_adjudication")
        if isinstance(textual_adjudication, dict):
            payload["textual_adjudication"] = self._compact_textual_adjudication_payload(textual_adjudication)
        return payload

    def _serialize_review_for_disk(self, review: HolisticReview) -> Any:
        if self.config.verbose:
            return review
        return self._compact_review_payload(to_jsonable(review))

    def _serialize_target_for_disk(self, target: VerificationTarget) -> dict[str, Any]:
        if self.config.verbose:
            return to_jsonable(target)
        return self._compact_target_payload(to_jsonable(target))

    def _serialize_target_result_for_disk(self, result: TargetVerificationResult) -> dict[str, Any]:
        if self.config.verbose:
            return to_jsonable(result)
        return self._compact_target_result_payload(to_jsonable(result))

    def _compact_review_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        compact = {
            key: to_jsonable(payload.get(key))
            for key in [
                "overall_alignment_label",
                "overall_alignment_score",
                "overall_rationale",
                "major_matches",
                "major_mismatches",
                "suspicious_areas",
                "uncertain_areas",
            ]
            if key in payload
        }
        backend = payload.get("backend")
        if isinstance(backend, dict) and backend:
            compact["backend"] = to_jsonable(backend)
        return compact

    def _compact_target_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        return {
            key: to_jsonable(payload.get(key))
            for key in [
                "target_id",
                "summary",
                "target_type",
                "polarity",
                "priority",
                "focality",
                "evidence_role",
                "verification_scope",
                "verification_mode",
                "context_anchor",
                "graph_refs",
                "anchor_refs",
                "strict_needed",
                "exactness_level",
                "stage1_status",
                "expected_count",
                "expected_text",
                "rationale",
                "contrastive_alternatives",
                "coverage_unit_ids",
                "mandatory_reasons",
                "selected_for_stage2",
            ]
            if key in payload
        }

    def _compact_target_result_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        compact = {
            key: to_jsonable(payload.get(key))
            for key in [
                "target_id",
                "final_status",
                "confidence",
                "rationale",
                "correction_score",
                "timed_out",
                "termination_reason",
                "elapsed_seconds",
                "evidence_summary",
                "budgets_used",
                "coverage",
                "evidence_quality",
                "evidence_sources",
                "count_summary",
            ]
            if key in payload
        }
        traces = payload.get("tool_traces")
        if isinstance(traces, list):
            compact["tool_traces"] = [
                self._compact_tool_trace_payload(item)
                for item in traces
                if isinstance(item, dict)
            ]
        return compact

    def _compact_tool_trace_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        compact = {
            "action": str(payload.get("action", "")).strip(),
            "expert_name": str(payload.get("expert_name", "")).strip(),
            "status": str(payload.get("status", "")).strip(),
        }
        request = payload.get("request")
        response = payload.get("response")
        compact_request: dict[str, Any] = {}
        if isinstance(request, dict):
            for key in ("query_phrase", "participant_slot", "label_hint", "sam_mode", "view_mode", "context_padding"):
                value = request.get(key)
                if value not in (None, "", [], {}):
                    compact_request[key] = to_jsonable(value)
            for key in ("region_ids", "seed_region_ids", "anchor_region_ids"):
                value = request.get(key)
                if isinstance(value, list) and value:
                    compact_request[key] = [str(item) for item in value if str(item).strip()]
            crop_query = request.get("crop_query")
            if isinstance(crop_query, dict):
                crop_payload = {}
                for key in ("primitive_type", "question", "choices", "supporting_only"):
                    value = crop_query.get(key)
                    if value not in (None, "", [], {}):
                        crop_payload[key] = to_jsonable(value)
                if crop_payload:
                    compact_request["crop_query"] = crop_payload
            geometry_query = request.get("geometry_query")
            if isinstance(geometry_query, dict) and geometry_query.get("op"):
                compact_request["geometry_query"] = {"op": str(geometry_query.get("op"))}
            depth_query = request.get("depth_query")
            if isinstance(depth_query, dict) and depth_query.get("op"):
                compact_request["depth_query"] = {"op": str(depth_query.get("op"))}
            text_query = request.get("text_query")
            if isinstance(text_query, dict):
                text_payload = {}
                if text_query.get("region_ids"):
                    text_payload["region_ids"] = [str(item) for item in text_query.get("region_ids", []) if str(item).strip()]
                if text_query.get("expected_text"):
                    text_payload["expected_text"] = str(text_query.get("expected_text"))
                if "allow_near_miss_reread" in text_query:
                    text_payload["allow_near_miss_reread"] = bool(text_query.get("allow_near_miss_reread"))
                if text_payload:
                    compact_request["text_query"] = text_payload
        if compact_request:
            compact["request"] = compact_request
        compact_response: dict[str, Any] = {}
        if isinstance(response, dict):
            for key in ("action_type", "action_intent", "expert_name", "verdict", "final_status", "summary", "selected_option", "answer"):
                value = response.get(key)
                if value not in (None, "", [], {}):
                    compact_response[key] = to_jsonable(value)
            confidence = response.get("confidence")
            if confidence is not None:
                compact_response["confidence"] = to_jsonable(confidence)
            evidence_summary = response.get("evidence_summary")
            if isinstance(evidence_summary, list) and evidence_summary:
                compact_response["evidence_summary"] = [str(evidence_summary[0])]
            elif isinstance(evidence_summary, str) and evidence_summary.strip():
                compact_response["evidence_summary"] = [evidence_summary.strip()]
            for key in ("justification", "rationale"):
                value = response.get(key)
                if value not in (None, "", [], {}):
                    compact_response[key] = to_jsonable(value)
        if compact_response:
            compact["response"] = compact_response
        return compact

    def _compact_textual_adjudication_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        compact = {
            key: to_jsonable(payload.get(key))
            for key in ["schema_version", "human_prompt_variant", "strict_rating", "strict_label", "human_rating", "human_label"]
            if key in payload
        }
        for variant in ("strict", "human"):
            details = payload.get(variant)
            if not isinstance(details, dict):
                continue
            compact[variant] = {
                key: to_jsonable(details.get(key))
                for key in [
                    "rating",
                    "label",
                    "ordinal_score",
                    "confidence",
                    "prompt_variant",
                    "rationale",
                    "evidence_summary",
                    "verification_uncertainties",
                    "prompt_internal_errors",
                    "prompt_external_errors",
                    "postprocess_adjustments",
                    "backend",
                    "input_digest",
                ]
                if key in details
            }
        return compact


def infer_default_scene_graph() -> str:
    return f"{DEFAULT_SCENE_GRAPH_DIR}/10-user.json"
