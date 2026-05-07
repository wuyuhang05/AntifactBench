from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from autoeval.common.image_ops import build_region_crop, load_image, normalized_to_xyxy, save_temp_image
from autoeval.common.verbose import VerboseConsole
from autoeval.data.scene_graph_loader import SceneGraph
from autoeval.experts.base import normalize_bbox
from autoeval.experts.registry import VisualExpertRegistry, VisualExpertRuntimeConfig
from autoeval.stage1.schemas import (
    DepthQuery,
    GeometryQuery,
    HolisticReview,
    PlannerDecision,
    SegmentPointPlan,
    TargetVerificationResult,
    TextQuery,
    ToolTrace,
    VerificationTarget,
    clamp_score,
    coerce_segment_point_plan,
    coerce_crop_query,
    coerce_depth_query,
    coerce_geometry_query,
    coerce_text_query,
    normalize_sam_mode,
    stage1_status_score,
    status_score,
)
from autoeval.stage2.planner import TargetPlanner


def _is_full_image_region(region: dict[str, Any]) -> bool:
    if bool(region.get("mask_path") or region.get("has_mask")):
        return False
    bbox = region.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return True
    try:
        x1, y1, x2, y2 = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return True
    return x1 <= 0.02 and y1 <= 0.02 and x2 >= 0.98 and y2 >= 0.98


def summarize_evidence_metadata(tool_traces: list[ToolTrace]) -> tuple[str, list[str]]:
    localization_sources: set[str] = set()
    evidence_sources: set[str] = set()
    used_spatial = False

    def record_regions(regions: list[dict[str, Any]]) -> None:
        for region in regions:
            source_expert = str(region.get("source_expert", "")).strip().lower()
            if not source_expert:
                continue
            if source_expert in {"grounder", "groundingdino"}:
                evidence_sources.add("grounding_bbox")
                if not _is_full_image_region(region):
                    localization_sources.add("grounding_bbox")
            elif source_expert in {"segmenter", "sam3"}:
                if bool(region.get("mask_path") or region.get("has_mask")):
                    evidence_sources.add("segmenter_mask")
                    localization_sources.add("segmenter_mask")
                else:
                    evidence_sources.add("segmenter_bbox")
                    if not _is_full_image_region(region):
                        localization_sources.add("segmenter_bbox")

    for trace in tool_traces:
        if not trace.action.startswith("call_") or trace.status != "ok":
            continue
        response_regions = trace.response.get("regions", [])
        if isinstance(response_regions, list):
            record_regions([region for region in response_regions if isinstance(region, dict)])
        resolved_regions = trace.request.get("resolved_regions", [])
        if isinstance(resolved_regions, list):
            record_regions([region for region in resolved_regions if isinstance(region, dict)])
        if trace.action == "call_crop_vlm" and trace.request.get("resolved_regions"):
            evidence_sources.add("crop_vlm")
        if trace.action == "call_geometry":
            evidence_sources.add("geometry")
            used_spatial = True
        if trace.action == "call_depth":
            evidence_sources.add("depth")
            used_spatial = True
        if trace.action == "call_text_exact":
            evidence_sources.add("text_exact")

    if used_spatial and localization_sources:
        quality = "localized_plus_geometry"
    elif len(localization_sources) >= 2:
        quality = "localized_multi_tool"
    elif localization_sources:
        quality = "localized_single_tool"
    else:
        quality = "full_image_only"

    ordered_sources = [
        source
        for source in ["grounding_bbox", "segmenter_bbox", "segmenter_mask", "crop_vlm", "geometry", "depth", "text_exact"]
        if source in evidence_sources
    ]
    return quality, ordered_sources


@dataclass
class ControllerBudgets:
    max_planner_turns: int = 15
    # Diagnostic only: records total expert calls for traces/debugging, but does not hard-stop Stage 2.
    max_steps: int = 6
    max_grounder_calls: int = 3
    max_segment_calls: int = 2
    max_crop_calls: int = 2
    max_geometry_calls: int = 1
    max_depth_calls: int = 1
    max_text_calls: int = 1
    max_target_seconds: int = 300


class BoundedTargetController:
    def __init__(
        self,
        *,
        expert_registry: VisualExpertRegistry,
        planner: TargetPlanner,
        budgets: ControllerBudgets,
        runtime_config: VisualExpertRuntimeConfig | None = None,
        logger: VerboseConsole | None = None,
    ) -> None:
        self.expert_registry = expert_registry
        self.grounder = self.expert_registry.get_by_kind("grounder")
        self.segmenter = self.expert_registry.get_by_kind("segmenter")
        self.crop_vlm = self.expert_registry.get_required("crop_vlm")
        self.geometry = self.expert_registry.get_required("geometry")
        self.depth = self.expert_registry.get("depth")
        self.text_exact = self.expert_registry.get("text_exact")
        self.planner = planner
        self.budgets = budgets
        self.runtime_config = runtime_config or VisualExpertRuntimeConfig()
        self.logger = logger or VerboseConsole(False)

    def verify_target(
        self,
        *,
        scene_graph: SceneGraph,
        image_path: str,
        stage1_review: HolisticReview,
        target: VerificationTarget,
        artifact_dir: str | Path | None = None,
    ) -> TargetVerificationResult:
        self.logger.target_start(target=target)
        started_at = time.monotonic()
        deadline = started_at + float(max(1, int(self.budgets.max_target_seconds)))
        tool_traces: list[ToolTrace] = []
        tool_history: list[dict[str, Any]] = []
        region_memory: list[dict[str, Any]] = []
        participant_memory: dict[str, list[str]] = {}
        used = {
            "planner_turns": 0,
            "steps": 0,
            "grounder_calls": 0,
            "segment_calls": 0,
            "crop_calls": 0,
            "geometry_calls": 0,
            "depth_calls": 0,
            "text_calls": 0,
        }
        region_counter = 0
        final_decision: PlannerDecision | None = None
        timeout_trace: ToolTrace | None = None

        while used["planner_turns"] < self.budgets.max_planner_turns:
            if self._target_deadline_reached(deadline):
                timeout_trace = self._target_timeout_trace(
                    target_id=target.target_id,
                    started_at=started_at,
                    used=used,
                )
                break
            remaining = self._remaining_budgets(used)
            budget_exhausted = self._budget_exhausted(remaining)
            decision = self.planner.plan(
                scene_graph=scene_graph,
                image_path=image_path,
                stage1_review=stage1_review,
                target=target,
                region_memory=self._region_memory_for_prompt(region_memory),
                participant_memory=self._participant_memory_for_prompt(participant_memory),
                tool_history=tool_history,
                remaining_budgets=remaining,
                budget_exhausted=budget_exhausted,
            )
            used["planner_turns"] += 1
            self.logger.planner_decision(
                target_id=target.target_id,
                turn_index=used["planner_turns"],
                decision=decision,
                remaining_budgets=remaining,
                budget_exhausted=budget_exhausted,
            )
            tool_traces.append(
                ToolTrace(
                    action="planner_decision",
                    expert_name="planner",
                    backend=decision.backend,
                    status="ok",
                    request={
                        "remaining_budgets": remaining,
                        "budget_exhausted": budget_exhausted,
                        "region_memory": self._region_memory_for_prompt(region_memory),
                        "participant_memory": self._participant_memory_for_prompt(participant_memory),
                    },
                    response={
                        "action_type": decision.action_type,
                        "action_intent": decision.action_intent,
                        "expert_name": decision.expert_name,
                        "arguments": decision.arguments,
                        "justification": decision.justification,
                        "final_status": decision.final_status,
                        "confidence": decision.confidence,
                        "rationale": decision.rationale,
                        "evidence_summary": decision.evidence_summary,
                    },
                )
            )
            tool_history.append(
                {
                    "kind": "decision",
                    "turn_index": used["planner_turns"],
                    "action_type": decision.action_type,
                    "action_intent": decision.action_intent,
                    "expert_name": decision.expert_name,
                    "arguments": decision.arguments,
                    "justification": decision.justification,
                }
            )

            if self._target_deadline_reached(deadline):
                timeout_trace = self._target_timeout_trace(
                    target_id=target.target_id,
                    started_at=started_at,
                    used=used,
                )
                break
            if decision.action_type == "finalize":
                final_decision = decision
                break

            observation, region_counter = self._execute_expert_call(
                decision=decision,
                scene_graph=scene_graph,
                image_path=image_path,
                target=target,
                region_memory=region_memory,
                participant_memory=participant_memory,
                region_counter=region_counter,
                used=used,
                remaining=remaining,
                artifact_dir=artifact_dir,
            )
            tool_traces.append(observation["trace"])
            tool_history.append(observation["history_item"])
            self.logger.expert_result(target_id=target.target_id, trace=observation["trace"])
            auto_finalize = self._maybe_short_circuit_count_success(
                target=target,
                tool_traces=tool_traces,
                latest_trace=observation["trace"],
            )
            if auto_finalize is not None:
                final_decision = auto_finalize
                break
            if self._target_deadline_reached(deadline):
                timeout_trace = self._target_timeout_trace(
                    target_id=target.target_id,
                    started_at=started_at,
                    used=used,
                )
                break

        if timeout_trace is not None:
            tool_traces.append(timeout_trace)
            tool_history.append(
                {
                    "kind": "timeout",
                    "summary": timeout_trace.response.get("summary", ""),
                }
            )
            final_decision = PlannerDecision(
                action_type="finalize",
                action_intent="budget_forced_finalize",
                justification=(
                    f"Target verification exceeded max_target_seconds={int(self.budgets.max_target_seconds)}."
                ),
                final_status="uncertain",
                confidence=0.2,
                rationale=(
                    "Target verification hit the controller wall-clock timeout before the target could be resolved."
                ),
                evidence_summary=[item.get("summary", "") for item in tool_history[-4:] if item.get("summary")][:4],
                backend=self.planner.client.metadata(
                    fallback_used=False,
                    backend_type="stage2_target_timeout",
                ),
                raw_response={},
            )

        if final_decision is None:
            final_decision = PlannerDecision(
                action_type="finalize",
                action_intent="budget_forced_finalize",
                justification="Planner hit the planner-turn budget without finalizing.",
                final_status="uncertain",
                confidence=0.35,
                rationale="Planner did not finalize before the planner-turn budget was exhausted.",
                evidence_summary=[item.get("summary", "") for item in tool_history[-4:] if item.get("summary")][:4],
                backend=self.planner.client.metadata(
                    fallback_used=False,
                    backend_type="stage2_target_planner_forced_finalize",
                ),
                raw_response={},
            )
        final_decision = self._calibrate_final_decision(
            final_decision=final_decision,
            tool_traces=tool_traces,
            target=target,
        )
        count_summary = self._build_count_summary(
            target=target,
            tool_traces=tool_traces,
        )

        correction_score = status_score(final_decision.final_status) - stage1_status_score(target.stage1_status)
        coverage = self._coverage(tool_traces=tool_traces, final_status=final_decision.final_status)
        evidence_quality, evidence_sources = summarize_evidence_metadata(tool_traces)
        rationale = final_decision.rationale or final_decision.justification or "Planner finalized from available evidence."
        elapsed_seconds = round(time.monotonic() - started_at, 3)
        result = TargetVerificationResult(
            target_id=target.target_id,
            final_status=final_decision.final_status,
            confidence=clamp_score(final_decision.confidence, default=0.5),
            rationale=rationale,
            correction_score=float(correction_score),
            timed_out=timeout_trace is not None,
            termination_reason="target_timeout" if timeout_trace is not None else "",
            elapsed_seconds=elapsed_seconds,
            evidence_summary=final_decision.evidence_summary,
            tool_traces=tool_traces,
            budgets_used=used,
            coverage=coverage,
            evidence_quality=evidence_quality,
            evidence_sources=evidence_sources,
            count_summary=count_summary,
            backend=final_decision.backend,
            raw_response=final_decision.raw_response,
        )
        self.logger.target_end(
            target_id=target.target_id,
            final_status=result.final_status,
            confidence=float(result.confidence),
            rationale=result.rationale,
        )
        return result

    def _execute_expert_call(
        self,
        *,
        decision: PlannerDecision,
        scene_graph: SceneGraph,
        image_path: str,
        target: VerificationTarget,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
        region_counter: int,
        used: dict[str, int],
        remaining: dict[str, int],
        artifact_dir: str | Path | None,
    ) -> tuple[dict[str, Any], int]:
        if self._budget_exhausted(remaining):
            return self._budget_observation(decision, remaining), region_counter

        if self.grounder is not None and decision.expert_name == self.grounder.expert_name:
            return self._call_grounder(
                decision=decision,
                image_path=image_path,
                target=target,
                region_memory=region_memory,
                participant_memory=participant_memory,
                region_counter=region_counter,
                used=used,
                artifact_dir=artifact_dir,
            )
        if self.segmenter is not None and decision.expert_name == self.segmenter.expert_name:
            return self._call_segmenter(
                decision=decision,
                image_path=image_path,
                region_memory=region_memory,
                participant_memory=participant_memory,
                region_counter=region_counter,
                used=used,
                artifact_dir=artifact_dir,
            )
        if decision.expert_name == self.crop_vlm.expert_name:
            return self._call_crop_vlm(
                decision=decision,
                image_path=image_path,
                target=target,
                region_memory=region_memory,
                used=used,
                artifact_dir=artifact_dir,
            ), region_counter
        if decision.expert_name == self.geometry.expert_name:
            return self._call_geometry(
                decision=decision,
                region_memory=region_memory,
                used=used,
            ), region_counter
        if self.depth is not None and decision.expert_name == self.depth.expert_name:
            return self._call_depth(
                decision=decision,
                image_path=image_path,
                region_memory=region_memory,
                used=used,
            ), region_counter
        if self.text_exact is not None and decision.expert_name == self.text_exact.expert_name:
            return self._call_text_exact(
                decision=decision,
                image_path=image_path,
                region_memory=region_memory,
                used=used,
                artifact_dir=artifact_dir,
            ), region_counter
        return self._invalid_observation(
            decision=decision,
            reason=f"Unsupported expert `{decision.expert_name}`.",
        ), region_counter

    def _call_grounder(
        self,
        *,
        decision: PlannerDecision,
        image_path: str,
        target: VerificationTarget,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
        region_counter: int,
        used: dict[str, int],
        artifact_dir: str | Path | None = None,
    ) -> tuple[dict[str, Any], int]:
        del artifact_dir
        if used["grounder_calls"] >= self.budgets.max_grounder_calls:
            return self._budget_observation(decision, self._remaining_budgets(used)), region_counter
        query_phrase = str(decision.arguments.get("query_phrase", "")).strip()
        role = str(decision.arguments.get("role", "target")).strip().lower() or "target"
        participant_slot = str(decision.arguments.get("participant_slot", "")).strip().lower()
        max_regions = self._bounded_int(
            decision.arguments.get("max_regions"),
            default=self.runtime_config.grounder_max_regions,
            lower=1,
        )
        invalid_reason = self._validate_short_phrase(query_phrase)
        if invalid_reason:
            return self._invalid_observation(decision=decision, reason=invalid_reason), region_counter

        outcome = self.grounder.ground(
            image_path=image_path,
            query_phrase=query_phrase,
            role=role,
            max_regions=max_regions,
            target_summary=target.summary,
        )
        used["grounder_calls"] += 1
        used["steps"] += 1
        backend_error = self._validate_expert_backend(
            expected_expert=self.grounder.expert_name,
            backend=outcome.backend,
        )
        if backend_error:
            outcome.status = "error"
            outcome.verdict = "uncertain"
            outcome.confidence = 0.0
            outcome.summary = f"{outcome.summary} Backend validation failed: {backend_error}".strip()
            outcome.candidate_regions = []
        registered_regions, region_counter = self._register_regions(
            region_memory=region_memory,
            candidate_regions=outcome.candidate_regions,
            source_expert=self.grounder.expert_name,
            default_role=role,
            region_counter=region_counter,
        )
        region_ids = [item["region_id"] for item in registered_regions]
        self._update_participant_memory(participant_memory=participant_memory, participant_slot=participant_slot, region_ids=region_ids)
        trace = ToolTrace(
            action="call_grounder",
            expert_name=self.grounder.expert_name,
            backend=outcome.backend,
            status=outcome.status,
            request={
                "query_phrase": query_phrase,
                "role": role,
                "participant_slot": participant_slot,
                "max_regions": max_regions,
            },
            response={
                "verdict": outcome.verdict,
                "confidence": outcome.confidence,
                "summary": outcome.summary,
                "regions": registered_regions,
                "participant_slot": participant_slot,
            },
        )
        return (
            {
                "trace": trace,
                "history_item": {
                    "kind": "observation",
                    "expert_name": self.grounder.expert_name,
                    "status": outcome.status,
                    "verdict": outcome.verdict,
                    "confidence": outcome.confidence,
                    "summary": outcome.summary,
                    "region_count": len(region_ids),
                    "region_ids": region_ids,
                    "regions": registered_regions,
                    "participant_slot": participant_slot,
                },
            },
            region_counter,
        )

    def _call_segmenter(
        self,
        *,
        decision: PlannerDecision,
        image_path: str,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
        region_counter: int,
        used: dict[str, int],
        artifact_dir: str | Path | None,
    ) -> tuple[dict[str, Any], int]:
        if used["segment_calls"] >= self.budgets.max_segment_calls:
            return self._budget_observation(decision, self._remaining_budgets(used)), region_counter
        seed_region_ids = self._extract_region_ids(decision.arguments.get("region_ids"))
        participant_slot = str(decision.arguments.get("participant_slot", "")).strip().lower()
        sam_mode = normalize_sam_mode(decision.arguments.get("sam_mode"))
        point_plan = coerce_segment_point_plan(decision.arguments.get("point_plan"))
        if not seed_region_ids:
            return self._invalid_observation(decision=decision, reason="Segmenter requires non-empty `region_ids`."), region_counter
        candidate_regions = self._lookup_regions(region_memory, seed_region_ids)
        if not candidate_regions:
            return self._invalid_observation(decision=decision, reason="Segmenter region_ids did not match current region memory."), region_counter
        if not any(self._region_has_bbox(region) or bool(region.get("mask_path")) for region in candidate_regions):
            return self._invalid_observation(
                decision=decision,
                reason="Segmenter requires seed regions with either bbox or mask evidence.",
            ), region_counter
        if sam_mode in {"point", "box_plus_point"}:
            point_error = self._validate_segment_point_request(
                sam_mode=sam_mode,
                seed_region_ids=seed_region_ids,
                point_plan=point_plan,
            )
            if point_error:
                return self._invalid_observation(decision=decision, reason=point_error), region_counter
        label_hint = str(decision.arguments.get("label_hint", "")).strip()
        if label_hint:
            invalid_reason = self._validate_short_phrase(label_hint, allow_empty=True)
            if invalid_reason:
                return self._invalid_observation(decision=decision, reason=invalid_reason), region_counter
        max_regions = self._bounded_int(
            decision.arguments.get("max_regions"),
            default=self.runtime_config.segmenter_max_regions,
            lower=1,
        )
        outcome = self.segmenter.refine(
            image_path=image_path,
            candidate_regions=candidate_regions,
            max_regions=max_regions,
            label_hint=label_hint,
            sam_mode=sam_mode,
            point_plan=point_plan,
            artifact_dir=artifact_dir,
        )
        used["segment_calls"] += 1
        used["steps"] += 1
        backend_error = self._validate_expert_backend(
            expected_expert=self.segmenter.expert_name,
            backend=outcome.backend,
        )
        if backend_error:
            outcome.status = "error"
            outcome.verdict = "uncertain"
            outcome.confidence = 0.0
            outcome.summary = f"{outcome.summary} Backend validation failed: {backend_error}".strip()
            outcome.candidate_regions = []
        registered_regions, region_counter = self._register_regions(
            region_memory=region_memory,
            candidate_regions=outcome.candidate_regions,
            source_expert=self.segmenter.expert_name,
            default_role=candidate_regions[0].get("role", "target"),
            region_counter=region_counter,
        )
        output_region_ids = [item["region_id"] for item in registered_regions]
        self._update_participant_memory(participant_memory=participant_memory, participant_slot=participant_slot, region_ids=output_region_ids)
        raw_predictions = outcome.raw_output.get("predictions", []) if isinstance(outcome.raw_output, dict) else []
        candidate_count = 0
        selected_candidate_indices: list[int] = []
        if isinstance(raw_predictions, list):
            for item in raw_predictions:
                if isinstance(item, dict):
                    candidate_count += int(item.get("candidate_count", 0) or 0)
                    selected = item.get("selected_candidate_indices", [])
                    if isinstance(selected, list):
                        selected_candidate_indices.extend(
                            int(index) for index in selected if isinstance(index, int) or str(index).isdigit()
                        )
        trace = ToolTrace(
            action="call_segmenter",
            expert_name=self.segmenter.expert_name,
            backend=outcome.backend,
            status=outcome.status,
            request={
                "seed_region_ids": seed_region_ids,
                "resolved_seed_regions": self._region_memory_for_trace(candidate_regions),
                "participant_slot": participant_slot,
                "label_hint": label_hint,
                "max_regions": max_regions,
                "sam_mode": sam_mode,
                "point_plan": self._segment_point_plan_trace(point_plan),
            },
            response={
                "verdict": outcome.verdict,
                "confidence": outcome.confidence,
                "summary": outcome.summary,
                "regions": registered_regions,
                "participant_slot": participant_slot,
                "sam_mode": sam_mode,
                "candidate_count": candidate_count,
                "selected_candidate_indices": selected_candidate_indices,
                "sam_debug": outcome.raw_output,
            },
        )
        return (
            {
                "trace": trace,
                "history_item": {
                    "kind": "observation",
                    "expert_name": self.segmenter.expert_name,
                    "status": outcome.status,
                    "verdict": outcome.verdict,
                    "confidence": outcome.confidence,
                    "summary": outcome.summary,
                    "region_count": len(output_region_ids),
                    "region_ids": output_region_ids,
                    "regions": registered_regions,
                    "participant_slot": participant_slot,
                    "sam_mode": sam_mode,
                },
            },
            region_counter,
        )

    def _validate_segment_point_request(
        self,
        *,
        sam_mode: str,
        seed_region_ids: list[str],
        point_plan: SegmentPointPlan | None,
    ) -> str | None:
        if sam_mode not in {"point", "box_plus_point"}:
            return None
        if len(seed_region_ids) != 1:
            return "SAM3 point prompting currently requires exactly one seed `region_id`."
        if point_plan is None:
            return "SAM3 point prompting requires a structured `point_plan`."
        if point_plan.point_space != "crop_norm":
            return "SAM3 point prompting currently only supports `point_space=crop_norm`."
        if not point_plan.positive_points:
            return "SAM3 point prompting requires at least one positive point."
        return None

    def _segment_point_plan_trace(self, point_plan: SegmentPointPlan | None) -> dict[str, Any] | None:
        if point_plan is None:
            return None
        return {
            "positive_points": point_plan.positive_points,
            "negative_points": point_plan.negative_points,
            "point_space": point_plan.point_space,
            "why_point_mode": point_plan.why_point_mode,
        }

    def _call_crop_vlm(
        self,
        *,
        decision: PlannerDecision,
        image_path: str,
        target: VerificationTarget,
        region_memory: list[dict[str, Any]],
        used: dict[str, int],
        artifact_dir: str | Path | None,
    ) -> dict[str, Any]:
        if used["crop_calls"] >= self.budgets.max_crop_calls:
            return self._budget_observation(decision, self._remaining_budgets(used))
        region_ids = self._extract_region_ids(decision.arguments.get("region_ids"))
        max_crops = self._bounded_int(
            decision.arguments.get("max_crops"),
            default=self.runtime_config.crop_vlm_max_crops,
            lower=1,
            upper=max(1, int(self.runtime_config.crop_vlm_max_crops)),
        )
        view_mode = self._normalize_crop_view_mode(decision.arguments.get("view_mode"))
        context_padding = self._bounded_float(
            decision.arguments.get("context_padding"),
            default=0.12,
            lower=0.0,
            upper=0.6,
        )
        if region_ids:
            selected_regions = self._lookup_regions(region_memory, region_ids)[:max_crops]
            if not selected_regions:
                return self._invalid_observation(
                    decision=decision,
                    reason="crop_vlm `region_ids` did not match any grounded or segmented regions.",
                )
        else:
            region_ids = ["full_image"]
            selected_regions = [
                {
                    "region_id": "full_image",
                    "bbox": [0.0, 0.0, 1.0, 1.0],
                    "role": "full_image",
                    "source_expert": "full_image",
                    "confidence": 1.0,
                    "summary": "Fallback full-image region used because no localizer is active.",
                }
            ]
        anchor_region_ids = self._extract_region_ids(decision.arguments.get("anchor_region_ids"))
        anchor_regions = self._lookup_regions(region_memory, anchor_region_ids)
        crop_artifacts = self._build_crop_artifacts(
            image_path=image_path,
            candidate_regions=selected_regions,
            anchor_regions=anchor_regions,
            view_mode=view_mode,
            context_padding=context_padding,
            artifact_dir=artifact_dir,
        )
        crop_paths = [str(item["crop_path"]) for item in crop_artifacts if str(item.get("crop_path", "")).strip()]
        if not crop_paths:
            return self._invalid_observation(
                decision=decision,
                reason="crop_vlm could not build localized crop images from the selected regions.",
            )
        crop_query = coerce_crop_query(decision.arguments.get("crop_query"))
        if crop_query is None:
            return self._invalid_observation(
                decision=decision,
                reason="crop_vlm requires a planner-generated structured `crop_query` for one atomic semantic primitive.",
            )
        count_crop_error = self._count_crop_validation_error(
            target=target,
            crop_query=crop_query,
            region_ids=region_ids,
        )
        if count_crop_error:
            return self._invalid_observation(
                decision=decision,
                reason=count_crop_error,
            )
        outcome = self.crop_vlm.verify(
            crop_artifacts=crop_artifacts,
            target_summary=target.summary,
            target_type=target.target_type,
            stage1_status=target.stage1_status,
            evidence_role=target.evidence_role,
            contrastive_alternatives=target.contrastive_alternatives,
            crop_query=crop_query,
            evidence_hints=[target.context_anchor, *target.mandatory_reasons],
        )
        selected_option = ""
        if isinstance(outcome.raw_output, dict):
            selected_option = str(outcome.raw_output.get("selected_option") or "").strip()
        count_mode = (
            "semantic_qualified_count"
            if self._is_candidate_qualification_crop_query(
                target=target,
                crop_query=crop_query,
                region_ids=region_ids,
            )
            else ""
        )
        used["crop_calls"] += 1
        used["steps"] += 1
        backend_error = self._validate_expert_backend(
            expected_expert=self.crop_vlm.expert_name,
            backend=outcome.backend,
        )
        if backend_error:
            outcome.status = "error"
            outcome.verdict = "uncertain"
            outcome.confidence = 0.0
            outcome.summary = f"{outcome.summary} Backend validation failed: {backend_error}".strip()
        trace = ToolTrace(
            action="call_crop_vlm",
            expert_name=self.crop_vlm.expert_name,
            backend=outcome.backend,
            status=outcome.status,
            request={
                "region_ids": region_ids,
                "resolved_regions": self._region_memory_for_trace(selected_regions),
                "anchor_region_ids": anchor_region_ids,
                "resolved_anchor_regions": self._region_memory_for_trace(anchor_regions),
                "crop_count": len(crop_paths),
                "crop_artifacts": crop_artifacts,
                "crop_query": {
                    "primitive_type": crop_query.primitive_type,
                    "question": crop_query.question,
                    "choices": list(crop_query.choices),
                    "supporting_only": crop_query.supporting_only,
                },
                "evidence_role": target.evidence_role,
                "contrastive_alternatives": list(target.contrastive_alternatives),
                "view_mode": view_mode,
                "context_padding": context_padding,
                "count_mode": count_mode,
            },
            response={
                "verdict": outcome.verdict,
                "confidence": outcome.confidence,
                "summary": outcome.summary,
                "selected_option": selected_option,
                "raw_output": outcome.raw_output,
            },
        )
        history_item = {
            "kind": "observation",
            "expert_name": self.crop_vlm.expert_name,
            "status": outcome.status,
            "verdict": outcome.verdict,
            "confidence": outcome.confidence,
            "summary": outcome.summary,
            "region_count": len(region_ids),
            "region_ids": region_ids,
            "selected_option": selected_option,
        }
        if count_mode:
            history_item["count_mode"] = count_mode
        return {"trace": trace, "history_item": history_item}

    def _call_text_exact(
        self,
        *,
        decision: PlannerDecision,
        image_path: str,
        region_memory: list[dict[str, Any]],
        used: dict[str, int],
        artifact_dir: str | Path | None,
    ) -> dict[str, Any]:
        if self.text_exact is None:
            return self._invalid_observation(decision=decision, reason="text_exact expert is not active.")
        if used["text_calls"] >= self.budgets.max_text_calls:
            return self._budget_observation(decision, self._remaining_budgets(used))
        text_query = coerce_text_query(decision.arguments.get("text_query"))
        if text_query is None or not text_query.region_ids:
            return self._invalid_observation(
                decision=decision,
                reason="text_exact requires a planner-generated structured `text_query` with explicit `region_ids`.",
            )
        selected_regions = self._lookup_regions(region_memory, text_query.region_ids)
        if not selected_regions:
            return self._invalid_observation(
                decision=decision,
                reason="text_exact `region_ids` did not match any grounded or segmented regions.",
            )
        crop_paths: list[str] = []
        crop_artifacts: list[dict[str, Any]] = []
        for region in selected_regions:
            crop, crop_meta = build_region_crop(image_path, region)
            if crop is None:
                continue
            crop_path = save_temp_image(crop, directory=artifact_dir, prefix="text_crop_")
            crop_paths.append(crop_path)
            crop_artifacts.append(
                {
                    "region_id": region.get("region_id"),
                    "crop_path": crop_path,
                    "crop_mode": crop_meta.get("crop_mode"),
                    "crop_box": crop_meta.get("crop_box"),
                    "mask_path": crop_meta.get("mask_path"),
                    "label": region.get("label"),
                    "role": region.get("role"),
                    "source_expert": region.get("source_expert"),
                }
            )
        if not crop_paths:
            return self._invalid_observation(
                decision=decision,
                reason="text_exact could not build localized crop images from the selected regions.",
            )
        outcome = self.text_exact.evaluate(
            image_paths=crop_paths,
            expected_text=text_query.expected_text,
            allow_near_miss_reread=text_query.allow_near_miss_reread,
        )
        used["text_calls"] += 1
        used["steps"] += 1
        backend_error = self._validate_expert_backend(
            expected_expert=self.text_exact.expert_name,
            backend=outcome.backend,
        )
        if backend_error:
            outcome.status = "error"
            outcome.verdict = "uncertain"
            outcome.confidence = 0.0
            outcome.summary = f"{outcome.summary} Backend validation failed: {backend_error}".strip()
        trace = ToolTrace(
            action="call_text_exact",
            expert_name=self.text_exact.expert_name,
            backend=outcome.backend,
            status=outcome.status,
            request={
                "text_query": {
                    "region_ids": list(text_query.region_ids),
                    "expected_text": text_query.expected_text,
                    "allow_near_miss_reread": text_query.allow_near_miss_reread,
                },
                "resolved_regions": self._region_memory_for_trace(selected_regions),
                "crop_artifacts": crop_artifacts,
            },
            response={
                "verdict": outcome.verdict,
                "confidence": outcome.confidence,
                "summary": outcome.summary,
                "raw_output": outcome.raw_output,
            },
        )
        return {
            "trace": trace,
            "history_item": {
                "kind": "observation",
                "expert_name": self.text_exact.expert_name,
                "status": outcome.status,
                "verdict": outcome.verdict,
                "confidence": outcome.confidence,
                "summary": outcome.summary,
                "region_ids": list(text_query.region_ids),
            },
        }

    def _call_geometry(
        self,
        *,
        decision: PlannerDecision,
        region_memory: list[dict[str, Any]],
        used: dict[str, int],
    ) -> dict[str, Any]:
        if used["geometry_calls"] >= self.budgets.max_geometry_calls:
            return self._budget_observation(decision, self._remaining_budgets(used))
        query = coerce_geometry_query(decision.arguments.get("geometry_query"))
        if query is None or not query.op:
            return self._invalid_observation(
                decision=decision,
                reason="Geometry requires a planner-generated structured `geometry_query` with an explicit operation.",
            )
        all_region_ids = self._geometry_query_region_ids(query)
        if not all_region_ids:
            return self._invalid_observation(
                decision=decision,
                reason="Geometry requires planner-provided explicit localized region ids for its structured query.",
            )
        selected_regions = self._lookup_regions(region_memory, all_region_ids)
        if not selected_regions:
            return self._invalid_observation(
                decision=decision,
                reason="Geometry query region ids did not match current region memory.",
            )
        outcome = self.geometry.evaluate(geometry_query=query, candidate_regions=selected_regions)
        measurements = outcome.raw_output.get("measurements", {}) if isinstance(outcome.raw_output, dict) else {}
        count_mode = "raw_instance_count" if query.op == "count" else ""
        used["geometry_calls"] += 1
        used["steps"] += 1
        backend_error = self._validate_expert_backend(
            expected_expert=self.geometry.expert_name,
            backend=outcome.backend,
        )
        if backend_error:
            outcome.status = "error"
            outcome.verdict = "uncertain"
            outcome.confidence = 0.0
            outcome.summary = f"{outcome.summary} Backend validation failed: {backend_error}".strip()
        trace = ToolTrace(
            action="call_geometry",
            expert_name=self.geometry.expert_name,
            backend=outcome.backend,
            status=outcome.status,
            request={
                "geometry_query": query,
                "query_source": "planner",
                "resolved_regions": self._region_memory_for_trace(selected_regions),
                "count_mode": count_mode,
            },
            response={
                "verdict": outcome.verdict,
                "confidence": outcome.confidence,
                "summary": outcome.summary,
                "measurements": measurements,
                "used_regions": outcome.raw_output.get("used_regions", []),
            },
        )
        history_item = {
            "kind": "observation",
            "expert_name": self.geometry.expert_name,
            "status": outcome.status,
            "verdict": outcome.verdict,
            "confidence": outcome.confidence,
            "summary": outcome.summary,
            "region_count": len(all_region_ids),
            "region_ids": all_region_ids,
        }
        if count_mode:
            history_item["count_mode"] = count_mode
            history_item["count_reliability"] = str(measurements.get("count_reliability") or "raw_region_count")
            history_item["observed_count"] = measurements.get("observed_count")
            history_item["expected_count"] = measurements.get("expected_count")
        return {"trace": trace, "history_item": history_item}

    def _call_depth(
        self,
        *,
        decision: PlannerDecision,
        image_path: str,
        region_memory: list[dict[str, Any]],
        used: dict[str, int],
    ) -> dict[str, Any]:
        if used["depth_calls"] >= self.budgets.max_depth_calls:
            return self._budget_observation(decision, self._remaining_budgets(used))
        query = coerce_depth_query(decision.arguments.get("depth_query"))
        if query is None or not query.op:
            return self._invalid_observation(
                decision=decision,
                reason="Depth requires a planner-generated structured `depth_query` with an explicit operation.",
            )
        all_region_ids = self._depth_query_region_ids(query)
        if not all_region_ids:
            return self._invalid_observation(
                decision=decision,
                reason="Depth requires planner-provided explicit localized region ids for its structured query.",
            )
        selected_regions = self._lookup_regions(region_memory, all_region_ids)
        if not selected_regions:
            return self._invalid_observation(
                decision=decision,
                reason="Depth query region ids did not match current region memory.",
            )
        outcome = self.depth.evaluate(
            image_path=image_path,
            depth_query=query,
            candidate_regions=selected_regions,
        )
        used["depth_calls"] += 1
        used["steps"] += 1
        backend_error = self._validate_expert_backend(
            expected_expert=self.depth.expert_name,
            backend=outcome.backend,
        )
        if backend_error:
            outcome.status = "error"
            outcome.verdict = "uncertain"
            outcome.confidence = 0.0
            outcome.summary = f"{outcome.summary} Backend validation failed: {backend_error}".strip()
        trace = ToolTrace(
            action="call_depth",
            expert_name=self.depth.expert_name,
            backend=outcome.backend,
            status=outcome.status,
            request={
                "depth_query": query,
                "query_source": "planner",
                "resolved_regions": self._region_memory_for_trace(selected_regions),
            },
            response={
                "verdict": outcome.verdict,
                "confidence": outcome.confidence,
                "summary": outcome.summary,
                "depth_measurements": outcome.raw_output.get("depth_measurements", {}),
                "used_regions": outcome.raw_output.get("used_regions", []),
            },
        )
        return {
            "trace": trace,
            "history_item": {
                "kind": "observation",
                "expert_name": self.depth.expert_name,
                "status": outcome.status,
                "verdict": outcome.verdict,
                "confidence": outcome.confidence,
                "summary": outcome.summary,
                "region_ids": all_region_ids,
            },
        }

    def _budget_observation(self, decision: PlannerDecision, remaining: dict[str, int]) -> dict[str, Any]:
        trace = ToolTrace(
            action=f"call_{decision.expert_name}" if decision.expert_name else "call_expert",
            expert_name=decision.expert_name or "unknown",
            backend=decision.backend,
            status="blocked",
            request={"arguments": decision.arguments},
            response={"summary": "Expert call was blocked because the controller budget is exhausted.", "remaining_budgets": remaining},
        )
        return {
            "trace": trace,
            "history_item": {
                "kind": "observation",
                "expert_name": decision.expert_name or "unknown",
                "status": "blocked",
                "verdict": "uncertain",
                "confidence": 0.0,
                "summary": "Budget exhausted before the requested expert call could run.",
            },
        }

    def _invalid_observation(self, *, decision: PlannerDecision, reason: str) -> dict[str, Any]:
        trace = ToolTrace(
            action=f"call_{decision.expert_name}" if decision.expert_name else "call_expert",
            expert_name=decision.expert_name or "unknown",
            backend=decision.backend,
            status="invalid_request",
            request={"arguments": decision.arguments},
            response={"summary": reason},
        )
        return {
            "trace": trace,
            "history_item": {
                "kind": "observation",
                "expert_name": decision.expert_name or "unknown",
                "status": "invalid_request",
                "verdict": "uncertain",
                "confidence": 0.0,
                "summary": reason,
            },
        }

    def _validate_expert_backend(self, *, expected_expert: str, backend: dict[str, Any]) -> str | None:
        if not isinstance(backend, dict):
            return "Expert backend metadata is missing."
        backend_type = str(backend.get("backend_type", "")).strip().lower()
        expert_name = str(backend.get("expert_name", "")).strip().lower()
        real_backend = bool(backend.get("real_backend"))
        fallback_used = bool(backend.get("fallback_used"))

        expected = {
            self.crop_vlm.expert_name: "expert:crop_vlm",
            self.geometry.expert_name: "programmatic",
        }
        if self.grounder is not None:
            expected[self.grounder.expert_name] = "expert:groundingdino"
        if self.segmenter is not None:
            expected[self.segmenter.expert_name] = "expert:sam3"
        if self.depth is not None:
            expected[self.depth.expert_name] = "expert:depth_anything_v3"
        if self.text_exact is not None:
            expected[self.text_exact.expert_name] = "expert:text_exact"

        expected_backend_type = expected.get(expected_expert)
        if expected_backend_type is None:
            return f"Unknown expected expert backend for `{expected_expert}`."
        if backend_type != expected_backend_type:
            return f"Expected backend_type `{expected_backend_type}` but got `{backend_type}`."
        if expert_name and expert_name != expected_expert:
            return f"Expected expert_name `{expected_expert}` but got `{expert_name}`."
        if fallback_used:
            if expected_expert == (self.text_exact.expert_name if self.text_exact is not None else ""):
                requested_backend = str(backend.get("requested_backend", "")).strip()
                if requested_backend:
                    pass
                else:
                    return f"`{expected_expert}` reported fallback_used=true without a requested backend."
            else:
                return f"`{expected_expert}` reported fallback_used=true, which is not allowed."
        if not real_backend:
            return f"`{expected_expert}` did not report real_backend=true."
        return None

    def _register_regions(
        self,
        *,
        region_memory: list[dict[str, Any]],
        candidate_regions: list[dict[str, Any]],
        source_expert: str,
        default_role: str,
        region_counter: int,
    ) -> tuple[list[dict[str, Any]], int]:
        registered: list[dict[str, Any]] = []
        seen_keys: dict[tuple[Any, ...], dict[str, Any]] = {}
        for item in region_memory:
            role = str(item.get("role", default_role))
            bbox = item.get("bbox")
            if bbox:
                seen_keys[
                    (
                        "bbox",
                        tuple(round(float(bbox[index]), 4) for index in range(4)),
                        role,
                    )
                ] = item
            elif item.get("mask_path"):
                seen_keys[("mask_path", str(item.get("mask_path")).strip(), role)] = item
        for region in candidate_regions:
            bbox = region.get("bbox")
            mask_path = region.get("mask_path")
            if not bbox and not mask_path:
                continue
            role = str(region.get("role", default_role) or default_role)
            if bbox:
                key = (
                    "bbox",
                    tuple(round(float(bbox[index]), 4) for index in range(4)),
                    role,
                )
            else:
                key = ("mask_path", str(mask_path).strip(), role)
            existing = seen_keys.get(key)
            if existing is not None:
                registered.append(existing)
                continue
            region_counter += 1
            normalized = {
                "region_id": f"r_{region_counter}",
                "confidence": float(region.get("confidence", 0.0)),
                "label": str(region.get("label", "")),
                "role": role,
                "rationale": str(region.get("rationale", "")),
                "source_expert": source_expert,
            }
            if bbox:
                normalized["bbox"] = [float(value) for value in bbox]
            if region.get("mask_path"):
                normalized["mask_path"] = str(region.get("mask_path"))
            if region.get("mask_format"):
                normalized["mask_format"] = str(region.get("mask_format"))
            if region.get("mask_score") is not None:
                try:
                    normalized["mask_score"] = float(region.get("mask_score"))
                except (TypeError, ValueError):
                    pass
            region_memory.append(normalized)
            seen_keys[key] = normalized
            registered.append(normalized)
        return registered, region_counter

    def _lookup_regions(self, region_memory: list[dict[str, Any]], region_ids: list[str]) -> list[dict[str, Any]]:
        if not region_ids:
            return []
        memory_map = {str(item["region_id"]): item for item in region_memory if item.get("region_id")}
        return [memory_map[region_id] for region_id in region_ids if region_id in memory_map]

    def _extract_region_ids(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    def _build_crop_artifacts(
        self,
        *,
        image_path: str,
        candidate_regions: list[dict[str, Any]],
        anchor_regions: list[dict[str, Any]],
        view_mode: str,
        context_padding: float,
        artifact_dir: str | Path | None,
    ) -> list[dict[str, Any]]:
        crop_artifacts: list[dict[str, Any]] = []
        image = load_image(image_path) if view_mode in {"anchor_context", "both"} else None
        anchor_region_ids = [
            str(region.get("region_id")).strip()
            for region in anchor_regions
            if str(region.get("region_id", "")).strip()
        ]
        anchor_labels = [str(region.get("label", "")).strip() for region in anchor_regions if str(region.get("label", "")).strip()]
        for region in candidate_regions:
            if view_mode in {"tight", "both"}:
                crop, crop_meta = build_region_crop(image_path, region)
                if crop is not None:
                    crop_artifacts.append(
                        {
                            "region_id": region.get("region_id"),
                            "view_type": "tight",
                            "crop_path": save_temp_image(crop, directory=artifact_dir, prefix="crop_"),
                            "crop_mode": crop_meta.get("crop_mode"),
                            "crop_box": crop_meta.get("crop_box"),
                            "mask_path": crop_meta.get("mask_path"),
                            "label": region.get("label"),
                            "role": region.get("role"),
                            "anchor_region_ids": anchor_region_ids,
                            "anchor_labels": anchor_labels,
                            "source_expert": region.get("source_expert"),
                        }
                    )
            if view_mode in {"anchor_context", "both"} and image is not None:
                context_artifact = self._build_anchor_context_crop(
                    image=image,
                    target_region=region,
                    anchor_regions=anchor_regions,
                    context_padding=context_padding,
                    artifact_dir=artifact_dir,
                )
                if context_artifact is not None:
                    crop_artifacts.append(context_artifact)
        return crop_artifacts

    def _build_anchor_context_crop(
        self,
        *,
        image: Image.Image,
        target_region: dict[str, Any],
        anchor_regions: list[dict[str, Any]],
        context_padding: float,
        artifact_dir: str | Path | None,
    ) -> dict[str, Any] | None:
        image_size = image.size
        boxes: list[list[float]] = []
        target_bbox = self._region_bbox_with_mask(target_region, image_size=image_size)
        if target_bbox is not None:
            boxes.append(target_bbox)
        for anchor_region in anchor_regions:
            anchor_bbox = self._region_bbox_with_mask(anchor_region, image_size=image_size)
            if anchor_bbox is not None:
                boxes.append(anchor_bbox)
        if not boxes:
            return None
        union_bbox = self._expand_union_bbox(boxes, padding=context_padding)
        if union_bbox is None:
            return None
        crop_box = normalized_to_xyxy(tuple(union_bbox), image.size)
        crop = image.crop(crop_box)
        return {
            "region_id": target_region.get("region_id"),
            "view_type": "anchor_context",
            "crop_path": save_temp_image(crop, directory=artifact_dir, prefix="crop_"),
            "crop_mode": "anchor_context_bbox",
            "crop_box": list(crop_box),
            "mask_path": None,
            "label": target_region.get("label"),
            "role": target_region.get("role"),
            "anchor_region_ids": [
                str(region.get("region_id")).strip()
                for region in anchor_regions
                if str(region.get("region_id", "")).strip()
            ],
            "anchor_labels": [
                str(region.get("label", "")).strip()
                for region in anchor_regions
                if str(region.get("label", "")).strip()
            ],
            "source_expert": target_region.get("source_expert"),
        }

    def _region_bbox_with_mask(
        self,
        region: dict[str, Any],
        *,
        image_size: tuple[int, int],
    ) -> list[float] | None:
        bbox = normalize_bbox(region.get("bbox"))
        if bbox is not None:
            return bbox
        mask_path = str(region.get("mask_path", "")).strip()
        if not mask_path:
            return None
        return self._mask_bbox(mask_path=mask_path, image_size=image_size)

    def _mask_bbox(self, *, mask_path: str, image_size: tuple[int, int]) -> list[float] | None:
        try:
            mask = Image.open(mask_path).convert("L")
        except Exception:
            return None
        if mask.size != image_size:
            mask = mask.resize(image_size, Image.NEAREST)
        mask_box = mask.getbbox()
        if mask_box is None:
            return None
        width, height = image_size
        return normalize_bbox(
            [
                float(mask_box[0]) / float(width),
                float(mask_box[1]) / float(height),
                float(mask_box[2]) / float(width),
                float(mask_box[3]) / float(height),
            ]
        )

    def _expand_union_bbox(self, boxes: list[list[float]], *, padding: float) -> list[float] | None:
        if not boxes:
            return None
        x1 = min(box[0] for box in boxes)
        y1 = min(box[1] for box in boxes)
        x2 = max(box[2] for box in boxes)
        y2 = max(box[3] for box in boxes)
        width = max(1e-6, x2 - x1)
        height = max(1e-6, y2 - y1)
        return normalize_bbox(
            [
                x1 - (width * padding),
                y1 - (height * padding),
                x2 + (width * padding),
                y2 + (height * padding),
            ]
        )

    def _region_memory_for_prompt(self, region_memory: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "region_id": item.get("region_id"),
                "bbox": item.get("bbox"),
                "has_bbox": self._region_has_bbox(item),
                "confidence": item.get("confidence"),
                "label": item.get("label"),
                "role": item.get("role"),
                "source_expert": item.get("source_expert"),
                "has_mask": bool(item.get("mask_path")),
                "geometry_ready": self._region_geometry_ready(item),
                "geometry_source": self._region_geometry_source(item),
            }
            for item in region_memory
        ]

    def _region_memory_for_trace(self, region_memory: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "region_id": item.get("region_id"),
                "bbox": item.get("bbox"),
                "has_bbox": self._region_has_bbox(item),
                "confidence": item.get("confidence"),
                "label": item.get("label"),
                "role": item.get("role"),
                "source_expert": item.get("source_expert"),
                "has_mask": bool(item.get("mask_path")),
                "geometry_ready": self._region_geometry_ready(item),
                "geometry_source": self._region_geometry_source(item),
                "mask_path": item.get("mask_path"),
                "mask_format": item.get("mask_format"),
                "mask_score": item.get("mask_score"),
            }
            for item in region_memory
        ]

    def _participant_memory_for_prompt(self, participant_memory: dict[str, list[str]]) -> dict[str, list[str]]:
        return {
            str(slot): [str(region_id) for region_id in region_ids if str(region_id).strip()]
            for slot, region_ids in participant_memory.items()
            if region_ids
        }

    def _region_has_bbox(self, region: dict[str, Any]) -> bool:
        bbox = region.get("bbox")
        return isinstance(bbox, list) and len(bbox) == 4

    def _region_geometry_source(self, region: dict[str, Any]) -> str:
        has_bbox = self._region_has_bbox(region)
        has_mask = bool(region.get("mask_path"))
        if has_bbox and has_mask:
            return "mask+bbox"
        if has_mask:
            return "mask_only"
        if has_bbox:
            return "bbox_only"
        return "none"

    def _region_geometry_ready(self, region: dict[str, Any]) -> bool:
        return self._region_geometry_source(region) != "none"

    def _remaining_budgets(self, used: dict[str, int]) -> dict[str, int]:
        return {
            "planner_turns": max(0, self.budgets.max_planner_turns - used["planner_turns"]),
            "diagnostic_steps_remaining": max(0, self.budgets.max_steps - used["steps"]),
            "grounder_calls": max(0, self.budgets.max_grounder_calls - used["grounder_calls"]),
            "segment_calls": max(0, self.budgets.max_segment_calls - used["segment_calls"]),
            "crop_calls": max(0, self.budgets.max_crop_calls - used["crop_calls"]),
            "geometry_calls": max(0, self.budgets.max_geometry_calls - used["geometry_calls"]),
            "depth_calls": max(0, self.budgets.max_depth_calls - used["depth_calls"]),
            "text_calls": max(0, self.budgets.max_text_calls - used["text_calls"]),
        }

    def _budget_exhausted(self, remaining: dict[str, int]) -> bool:
        expert_remaining = [
            remaining.get("grounder_calls", 0),
            remaining.get("segment_calls", 0),
            remaining.get("crop_calls", 0),
            remaining.get("geometry_calls", 0),
            remaining.get("depth_calls", 0),
            remaining.get("text_calls", 0),
        ]
        return max(expert_remaining, default=0) <= 0

    def _bounded_int(self, value: Any, *, default: int, lower: int, upper: int | None = None) -> int:
        try:
            value_int = int(value)
        except (TypeError, ValueError):
            value_int = default
        if upper is None:
            return max(lower, value_int)
        return max(lower, min(upper, value_int))

    def _bounded_float(self, value: Any, *, default: float, lower: float, upper: float) -> float:
        try:
            value_float = float(value)
        except (TypeError, ValueError):
            value_float = default
        return max(lower, min(upper, value_float))

    def _normalize_crop_view_mode(self, value: Any) -> str:
        mode = str(value or "").strip().lower()
        if mode in {"tight", "anchor_context", "both"}:
            return mode
        return "tight"

    def _validate_short_phrase(self, value: str, *, allow_empty: bool = False) -> str | None:
        phrase = " ".join(value.split())
        if not phrase:
            return None if allow_empty else "Grounding-style experts require a non-empty short phrase."
        if len(phrase) > 64:
            return "Grounding-style queries must stay short; this query is too long."
        if any(token in phrase for token in ["?", "\n", "\t"]):
            return "Grounding-style queries must be short phrases, not questions."
        tokens = [token for token in re.split(r"\s+", phrase) if token]
        if len(tokens) > 6:
            return "Grounding-style queries must be short noun phrases, not long descriptions."
        return None

    def _coverage(self, *, tool_traces: list[ToolTrace], final_status: str) -> float:
        expert_traces = [trace for trace in tool_traces if trace.action.startswith("call_")]
        if not expert_traces:
            return 0.0
        ok_calls = sum(1 for trace in expert_traces if trace.status == "ok")
        base = min(1.0, ok_calls / max(1, len(expert_traces)))
        if final_status == "uncertain":
            return round(base * 0.7, 3)
        return round(base, 3)

    def _update_participant_memory(
        self,
        *,
        participant_memory: dict[str, list[str]],
        participant_slot: str,
        region_ids: list[str],
    ) -> None:
        slot = str(participant_slot or "").strip().lower()
        if not slot or not region_ids:
            return
        participant_memory[slot] = [str(region_id) for region_id in region_ids if str(region_id).strip()]

    def _target_deadline_reached(self, deadline: float) -> bool:
        return time.monotonic() >= deadline

    def _target_timeout_trace(
        self,
        *,
        target_id: str,
        started_at: float,
        used: dict[str, int],
    ) -> ToolTrace:
        elapsed_seconds = round(time.monotonic() - started_at, 3)
        return ToolTrace(
            action="target_timeout",
            expert_name="controller",
            backend=self.planner.client.metadata(
                fallback_used=False,
                backend_type="stage2_target_timeout",
            ),
            status="timeout",
            request={
                "target_id": target_id,
                "max_target_seconds": int(self.budgets.max_target_seconds),
                "budgets_used": dict(used),
            },
            response={
                "summary": (
                    f"Target controller exceeded max_target_seconds={int(self.budgets.max_target_seconds)} "
                    f"after {elapsed_seconds:.3f}s."
                ),
                "elapsed_seconds": elapsed_seconds,
            },
        )

    def _calibrate_final_decision(
        self,
        *,
        final_decision: PlannerDecision,
        tool_traces: list[ToolTrace],
        target: VerificationTarget,
    ) -> PlannerDecision:
        def _is_count_trace(trace: ToolTrace) -> bool:
            if trace.action == "call_crop_vlm":
                return str(trace.request.get("count_mode", "")).strip() == "semantic_qualified_count"
            if trace.action != "call_geometry":
                return False
            if str(trace.request.get("count_mode", "")).strip() == "raw_instance_count":
                return True
            geometry_query = trace.request.get("geometry_query")
            if isinstance(geometry_query, GeometryQuery):
                return geometry_query.op == "count"
            if isinstance(geometry_query, dict):
                return str(geometry_query.get("op", "")).strip() == "count"
            return False

        expert_verdicts = [
            str(trace.response.get("verdict", "")).strip().lower()
            for trace in tool_traces
            if trace.action.startswith("call_") and trace.status == "ok"
        ]
        expert_verdicts = [
            verdict
            for verdict in expert_verdicts
            if verdict in {"supported", "partially_supported", "uncertain", "contradicted"}
        ]
        if not expert_verdicts:
            return final_decision

        final_status = str(final_decision.final_status or "").strip().lower()
        confidence = clamp_score(final_decision.confidence, default=0.5)
        count_summary = self._build_count_summary(target=target, tool_traces=tool_traces)
        count_stability = str(count_summary.get("count_stability", "")).strip().lower()
        has_semantic_count_crop_evidence = any(
            trace.status == "ok"
            and trace.action == "call_crop_vlm"
            and str(trace.request.get("count_mode", "")).strip() == "semantic_qualified_count"
            for trace in tool_traces
        )
        has_structured_count_evidence = any(trace.status == "ok" and _is_count_trace(trace) for trace in tool_traces)
        non_count_contradicted = any(
            str(trace.response.get("verdict", "")).strip().lower() == "contradicted"
            for trace in tool_traces
            if trace.status == "ok" and not _is_count_trace(trace)
        )
        contradicted_traces = [
            trace
            for trace in tool_traces
            if trace.status == "ok"
            and trace.action.startswith("call_")
            and str(trace.response.get("verdict", "")).strip().lower() == "contradicted"
        ]
        has_spatial_or_text_corroboration = any(
            trace.status == "ok" and trace.action in {"call_geometry", "call_depth", "call_text_exact"}
            for trace in tool_traces
        )
        if self._is_counterexample_decisive_target(target) and "contradicted" in expert_verdicts:
            final_decision.final_status = "contradicted"
            final_decision.confidence = max(confidence, 0.74)
            if not str(final_decision.rationale or "").strip():
                final_decision.rationale = (
                    "A prompt-central universal/exclusive clause has direct counterexample evidence, "
                    "so a single supported violation is decisive."
                )
            return final_decision

        if final_status == "contradicted" and "contradicted" not in expert_verdicts:
            if target.expected_count is None and "uncertain" in expert_verdicts:
                final_decision.final_status = "uncertain"
                final_decision.confidence = min(confidence, 0.62)
            elif target.expected_count is None and ("partially_supported" in expert_verdicts or "supported" in expert_verdicts):
                final_decision.final_status = "partially_supported"
                final_decision.confidence = min(confidence, 0.66)
            if target.expected_count is None:
                return final_decision

        if final_status == "supported" and "supported" not in expert_verdicts:
            if target.expected_count is not None and has_structured_count_evidence:
                return final_decision
            if "contradicted" in expert_verdicts:
                final_decision.final_status = "uncertain"
                final_decision.confidence = min(confidence, 0.58)
            elif "uncertain" in expert_verdicts:
                final_decision.final_status = "partially_supported"
                final_decision.confidence = min(confidence, 0.62)
            return final_decision

        if final_status == "contradicted" and target.expected_count is not None and not non_count_contradicted:
            if count_stability == "low":
                final_decision.final_status = "uncertain"
                final_decision.confidence = min(confidence, 0.5)
                if not str(final_decision.rationale or "").strip():
                    final_decision.rationale = (
                        "Count mismatch evidence is too unstable to support a decisive contradiction."
                    )
                return final_decision
            if count_stability == "medium":
                final_decision.final_status = "partially_supported"
                final_decision.confidence = min(confidence, 0.58)
                if not str(final_decision.rationale or "").strip():
                    final_decision.rationale = (
                        "Count mismatch evidence suggests a likely miss but is not stable enough for a decisive contradiction."
                    )
                return final_decision

        if (
            final_status == "contradicted"
            and self._is_broad_semantic_target(target)
            and len(contradicted_traces) <= 1
            and not has_spatial_or_text_corroboration
            and any(verdict in expert_verdicts for verdict in {"supported", "partially_supported", "uncertain"})
        ):
            if "supported" in expert_verdicts or "partially_supported" in expert_verdicts:
                final_decision.final_status = "partially_supported"
                final_decision.confidence = min(confidence, 0.64)
            else:
                final_decision.final_status = "uncertain"
                final_decision.confidence = min(confidence, 0.6)
            if not str(final_decision.rationale or "").strip():
                final_decision.rationale = (
                    "A single local contradiction without corroborating opposite evidence is not decisive for this broad semantic target."
                )
            return final_decision

        evidence_quality, evidence_sources = summarize_evidence_metadata(tool_traces)
        needs_non_crop_corroboration = (
            (target.expected_count is not None and not has_semantic_count_crop_evidence)
            or target.verification_mode in {"geometry", "text", "depth"}
            or target.verification_scope == "global"
        )
        if needs_non_crop_corroboration:
            has_non_crop_exact_path = any(
                source in evidence_sources for source in {"geometry", "depth", "text_exact"}
            )
            if not has_non_crop_exact_path and "crop_vlm" in evidence_sources and final_decision.final_status in {
                "supported",
                "contradicted",
            }:
                final_decision.final_status = "uncertain"
                final_decision.confidence = min(confidence, 0.55)
                final_decision.rationale = (
                    final_decision.rationale
                    or "Crop-only local semantic evidence is not sufficient to finalize this count/geometry/text/global target."
                )
        if evidence_quality == "full_image_only" and final_decision.final_status == "supported":
            final_decision.final_status = "uncertain"
            final_decision.confidence = min(confidence, 0.5)
        return final_decision

    def _maybe_short_circuit_count_success(
        self,
        *,
        target: VerificationTarget,
        tool_traces: list[ToolTrace],
        latest_trace: ToolTrace,
    ) -> PlannerDecision | None:
        if target.expected_count is None:
            return None
        if latest_trace.status != "ok" or latest_trace.action != "call_geometry":
            return None
        if str(latest_trace.request.get("count_mode", "")).strip() != "raw_instance_count":
            return None
        if str(latest_trace.response.get("verdict", "")).strip().lower() != "supported":
            return None
        if self._is_counterexample_decisive_target(target):
            return None

        measurements = latest_trace.response.get("measurements")
        if not isinstance(measurements, dict):
            return None
        try:
            observed_count = int(measurements.get("observed_count"))
        except (TypeError, ValueError):
            return None
        if observed_count != int(target.expected_count):
            return None

        geometry_query = latest_trace.request.get("geometry_query")
        candidate_region_count = None
        if isinstance(geometry_query, GeometryQuery):
            candidate_region_count = len(list(geometry_query.subject_region_ids))
        elif isinstance(geometry_query, dict):
            subject_region_ids = geometry_query.get("subject_region_ids", [])
            if isinstance(subject_region_ids, list):
                candidate_region_count = len([str(item).strip() for item in subject_region_ids if str(item).strip()])
        if candidate_region_count is not None and candidate_region_count != int(target.expected_count):
            return None

        has_negative_count_evidence = any(
            trace.status == "ok"
            and trace.action == "call_crop_vlm"
            and str(trace.request.get("count_mode", "")).strip() == "semantic_qualified_count"
            and self._normalize_count_selected_option(
                selected_option=trace.response.get("selected_option"),
                verdict=trace.response.get("verdict"),
            )
            == "does_not_qualify"
            for trace in tool_traces
        )
        if has_negative_count_evidence:
            return None

        has_non_count_contradiction = any(
            trace.status == "ok"
            and trace.action.startswith("call_")
            and trace.action != "call_geometry"
            and str(trace.response.get("verdict", "")).strip().lower() == "contradicted"
            for trace in tool_traces
        )
        if has_non_count_contradiction:
            return None

        return PlannerDecision(
            action_type="finalize",
            action_intent="controller_short_circuit_count_success",
            justification=(
                "Pure raw count evidence already matches the expected count without any affirmative confound."
            ),
            final_status="supported",
            confidence=0.82,
            rationale=(
                f"Geometry raw-instance counting over the current atomic candidate regions reports "
                f"{observed_count}, matching the expected count {int(target.expected_count)}. "
                "No candidate has been affirmatively rejected as a confound, so continuing into "
                "segmentation or more crop probes is unnecessary for this count target."
            ),
            evidence_summary=[
                str(latest_trace.response.get("summary") or "").strip(),
            ],
            backend=self.planner.client.metadata(
                fallback_used=False,
                backend_type="stage2_target_controller_short_circuit_count",
            ),
            raw_response={
                "short_circuit_reason": "raw_count_match_without_negative_evidence",
                "observed_count": observed_count,
                "expected_count": int(target.expected_count),
            },
        )

    def _is_broad_semantic_target(self, target: VerificationTarget) -> bool:
        if target.expected_count is not None or target.expected_text:
            return False
        if target.target_type not in {"counterfactual_focal", "key_relation", "main_subject", "global_composition"}:
            return False
        return str(getattr(target, "verification_mode", "")).strip().lower() == "semantic"

    def _is_counterexample_decisive_target(self, target: VerificationTarget) -> bool:
        summary = f" {re.sub(r'[^a-z0-9]+', ' ', str(getattr(target, 'summary', '') or '').strip().lower())} "
        counterexample_patterns = (
            " all ",
            " every ",
            " only ",
            " none ",
            " empty ",
            " without ",
            " no other ",
            " no extra ",
            " single ",
            " shared ",
            " exactly one ",
        )
        if any(pattern in summary for pattern in counterexample_patterns):
            return True
        return bool(
            getattr(target, "expected_count", None) in {0, 1}
            and str(getattr(target, "verification_scope", "")).strip().lower() == "global"
        )

    def _build_count_summary(
        self,
        *,
        target: VerificationTarget,
        tool_traces: list[ToolTrace],
    ) -> dict[str, Any]:
        expected_count = target.expected_count
        if expected_count is None:
            return {}

        candidate_states: dict[tuple[str, ...], str] = {}
        candidate_strong: dict[tuple[str, ...], bool] = {}
        raw_observed_count: int | None = None
        has_raw_count_evidence = False

        for trace in tool_traces:
            if trace.status != "ok":
                continue
            if (
                trace.action == "call_crop_vlm"
                and str(trace.request.get("count_mode", "")).strip() == "semantic_qualified_count"
            ):
                region_ids = tuple(
                    str(item).strip()
                    for item in trace.request.get("region_ids", [])
                    if str(item).strip()
                )
                if not region_ids:
                    continue
                option = self._normalize_count_selected_option(
                    selected_option=trace.response.get("selected_option"),
                    verdict=trace.response.get("verdict"),
                )
                candidate_states[region_ids] = option
                candidate_strong[region_ids] = len(region_ids) == 1
                continue
            if (
                trace.action == "call_geometry"
                and str(trace.request.get("count_mode", "")).strip() == "raw_instance_count"
            ):
                measurements = trace.response.get("measurements")
                if isinstance(measurements, dict):
                    observed = measurements.get("observed_count")
                    try:
                        raw_observed_count = int(observed)
                    except (TypeError, ValueError):
                        raw_observed_count = raw_observed_count
                    has_raw_count_evidence = True

        qualified_count = 0
        rejected_count = 0
        uncertain_count = 0
        strong_candidate_count = 0
        for key, state in candidate_states.items():
            if candidate_strong.get(key, False):
                strong_candidate_count += 1
            if state == "qualifies":
                qualified_count += 1
            elif state == "does_not_qualify":
                rejected_count += 1
            else:
                uncertain_count += 1

        strong_semantic_candidate_evidence = bool(candidate_states) and all(candidate_strong.values())
        distinct_candidate_count = len(candidate_states)
        raw_count_consistent = None
        if has_raw_count_evidence and strong_semantic_candidate_evidence and raw_observed_count is not None:
            raw_count_consistent = bool(raw_observed_count == distinct_candidate_count)

        mismatch_decisive = (
            qualified_count > expected_count
            or (qualified_count + uncertain_count) < expected_count
        )
        if strong_semantic_candidate_evidence and mismatch_decisive and uncertain_count == 0 and raw_count_consistent is not False:
            count_stability = "high"
        elif strong_semantic_candidate_evidence and (mismatch_decisive or qualified_count != expected_count):
            count_stability = "medium"
        else:
            count_stability = "low"

        return {
            "expected_count": expected_count,
            "qualified_count": qualified_count,
            "rejected_count": rejected_count,
            "uncertain_count": uncertain_count,
            "distinct_candidate_count": distinct_candidate_count,
            "has_semantic_candidate_evidence": bool(candidate_states),
            "strong_semantic_candidate_evidence": strong_semantic_candidate_evidence,
            "has_raw_count_evidence": has_raw_count_evidence,
            "raw_observed_count": raw_observed_count,
            "raw_count_consistent": raw_count_consistent,
            "count_stability": count_stability,
        }

    def _normalize_count_selected_option(self, *, selected_option: Any, verdict: Any) -> str:
        text = str(selected_option or "").strip().lower()
        if text in {"qualifies", "qualify", "qualified"}:
            return "qualifies"
        if text in {"does_not_qualify", "does not qualify", "not_qualify", "not qualify", "rejected"}:
            return "does_not_qualify"
        if text == "uncertain":
            return "uncertain"
        normalized_verdict = str(verdict or "").strip().lower()
        if normalized_verdict == "supported":
            return "qualifies"
        if normalized_verdict == "contradicted":
            return "does_not_qualify"
        return "uncertain"

    def _is_candidate_qualification_crop_query(
        self,
        *,
        target: VerificationTarget,
        crop_query: Any,
        region_ids: list[str],
    ) -> bool:
        if target.expected_count is None or len(region_ids) != 1:
            return False
        choices = getattr(crop_query, "choices", None)
        if not isinstance(choices, list) or not choices:
            return False
        normalized = {self._normalize_count_selected_option(selected_option=item, verdict=None) for item in choices}
        return {"qualifies", "does_not_qualify", "uncertain"}.issubset(normalized)

    def _count_crop_validation_error(
        self,
        *,
        target: VerificationTarget,
        crop_query: Any,
        region_ids: list[str],
    ) -> str | None:
        if target.expected_count is None:
            return None
        if self._is_candidate_qualification_crop_query(
            target=target,
            crop_query=crop_query,
            region_ids=region_ids,
        ):
            return None
        return (
            "Quantity targets may use `crop_vlm` only for literal single-candidate qualification "
            "with choices like `qualifies` / `does_not_qualify` / `uncertain`. "
            "For plain visible counts, keep the atomic candidate regions and use `geometry.count` instead."
        )

    def _geometry_query_region_ids(self, query: GeometryQuery) -> list[str]:
        ordered = []
        for region_id in [*query.subject_region_ids, *query.object_region_ids, *query.anchor_region_ids]:
            normalized = str(region_id).strip()
            if normalized and normalized not in ordered:
                ordered.append(normalized)
        return ordered

    def _depth_query_region_ids(self, query: DepthQuery) -> list[str]:
        ordered = []
        for region_id in [*query.subject_region_ids, *query.object_region_ids, *query.anchor_region_ids]:
            normalized = str(region_id).strip()
            if normalized and normalized not in ordered:
                ordered.append(normalized)
        return ordered
