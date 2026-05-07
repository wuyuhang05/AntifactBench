from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from autoeval.common.ratings import (
    PREDICTABLE_RATINGS,
    RATING_TO_LEGACY_LABEL,
    legacy_label_to_rating,
    normalize_legacy_label,
    normalize_rating,
)
from autoeval.llm.gpt_client import RepoGPTClient
from autoeval.stage1.schemas import HolisticReview, TargetVerificationResult, ToolTrace, VerificationTarget
from prompts.aggregate.textual_adjudication import (
    STRICT_TEXTUAL_ADJUDICATION_SYSTEM_PROMPT,
    build_image_aware_human_adjudication_system_prompt,
    build_human_textual_adjudication_system_prompt,
)
from prompts.aggregate.textual_human_prompt_variants import (
    DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT,
    normalize_textual_human_prompt_variant,
)


TEXTUAL_ADJUDICATION_LABELS = (
    "EXACT",
    "SLIGHT_DEVIATION",
    "CLEAR_DEVIATION",
    "MISSING_OR_OPPOSITE",
)
TEXTUAL_ADJUDICATION_LABEL_RANK = {
    "EXACT": 0,
    "SLIGHT_DEVIATION": 1,
    "CLEAR_DEVIATION": 2,
    "MISSING_OR_OPPOSITE": 3,
}
TEXTUAL_ADJUDICATION_RANK_LABEL = {rank: label for label, rank in TEXTUAL_ADJUDICATION_LABEL_RANK.items()}
TEXTUAL_ADJUDICATION_LABEL_SCORE = {
    label: legacy_label_to_rating(label)
    for label in TEXTUAL_ADJUDICATION_LABELS
}
TEXTUAL_ADJUDICATION_SCHEMA_VERSION = "textual_adjudication.v12"
ERROR_TARGET_LABELS = {
    "MAINOBJ",
    "PART",
    "COLOUR",
    "TEXTURE",
    "SHAPE",
    "NUMBER",
    "RELATION",
    "LOGIC",
    "SYMBOL",
    "BG",
}
ERROR_TARGET_ALIASES = {
    "COLOR": "COLOUR",
    "OBJECT": "MAINOBJ",
    "MAIN_OBJECT": "MAINOBJ",
    "MAINOBJECT": "MAINOBJ",
}
ERROR_SEVERITIES = {"SLIGHT", "CLEAR", "FATAL"}
EXTERNAL_ERROR_SEVERITIES = {"SLIGHT", "CLEAR"}
ERROR_SEVERITY_ALIASES = {
    "MINOR": "SLIGHT",
    "MAJOR": "CLEAR",
}
ERROR_TYPES = {"MISSING", "DEVIATION", "WRONG", "REDUNDANT", "INCONSISTENT"}
ERROR_TYPE_ALIASES = {
    "INCORRECT": "WRONG",
    "INCONSISTENCY": "INCONSISTENT",
    "EXTRA": "REDUNDANT",
}


class TextualAdjudicator:
    def __init__(
        self,
        client: RepoGPTClient,
        *,
        max_output_tokens: int = 1800,
        human_prompt_variant: str = DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT,
    ) -> None:
        self.client = client
        self.max_output_tokens = max_output_tokens
        self.human_prompt_variant = normalize_textual_human_prompt_variant(human_prompt_variant)

    def adjudicate(
        self,
        *,
        case_label: str,
        benchmark_row: Any,
        stage1_review: HolisticReview,
        selected_targets: list[VerificationTarget],
        target_results: list[TargetVerificationResult],
        aggregate_scores: dict[str, Any] | None = None,
        stage1_metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        evidence_package = self._build_evidence_package(
            case_label=case_label,
            benchmark_row=benchmark_row,
            stage1_review=stage1_review,
            selected_targets=selected_targets,
            target_results=target_results,
            stage1_metadata=stage1_metadata or {},
            aggregate_scores=aggregate_scores or {},
        )
        strict_llm_evidence_package = self._build_strict_llm_evidence_package(evidence_package)
        human_llm_evidence_package = self._build_human_llm_evidence_package(evidence_package)
        strict = self._run_variant(
            variant_name="strict",
            system_prompt=STRICT_TEXTUAL_ADJUDICATION_SYSTEM_PROMPT,
            llm_evidence_package=strict_llm_evidence_package,
            guardrail_evidence_package=evidence_package,
            case_label=case_label,
            selected_targets=selected_targets,
            target_results=target_results,
            apply_strict_guardrails=True,
            image_paths=None,
            user_preamble="Adjudicate the following case using only this textual evidence package.",
        )
        human = self._run_variant(
            variant_name="human",
            system_prompt=build_image_aware_human_adjudication_system_prompt(self.human_prompt_variant),
            llm_evidence_package=human_llm_evidence_package,
            guardrail_evidence_package=evidence_package,
            case_label=case_label,
            selected_targets=selected_targets,
            target_results=target_results,
            apply_strict_guardrails=False,
            image_paths=self._human_image_paths(benchmark_row),
            user_preamble=(
                "Adjudicate the following case using the image and this structured evidence package. "
                "Use the image as primary evidence and the evidence package as corroborating context."
            ),
        )
        human = self._apply_human_guardrails(
            human=human,
            strict=strict,
            evidence_package=evidence_package,
            aggregate_scores=aggregate_scores or {},
        )
        return {
            "schema_version": TEXTUAL_ADJUDICATION_SCHEMA_VERSION,
            "human_prompt_variant": self.human_prompt_variant,
            "strict_rating": strict["rating"],
            "strict_label": strict["label"],
            "human_rating": human["rating"],
            "human_label": human["label"],
            "strict": strict,
            "human": human,
        }

    def _run_variant(
        self,
        *,
        variant_name: str,
        system_prompt: str,
        llm_evidence_package: dict[str, Any],
        guardrail_evidence_package: dict[str, Any],
        case_label: str,
        selected_targets: list[VerificationTarget],
        target_results: list[TargetVerificationResult],
        apply_strict_guardrails: bool,
        image_paths: list[str] | None,
        user_preamble: str,
    ) -> dict[str, Any]:
        payload = self.client.generate_json(
            system_prompt=system_prompt,
            user_text=(
                f"{user_preamble}\n\n"
                f"{json.dumps(llm_evidence_package, ensure_ascii=False, indent=2)}"
            ),
            image_paths=image_paths,
            max_output_tokens=self.max_output_tokens,
        )
        if not isinstance(payload, dict):
            raise RuntimeError(f"Textual adjudication ({variant_name}) did not return a JSON object.")
        label = normalize_legacy_label(payload.get("rating"))
        if label is None:
            label = normalize_legacy_label(payload.get("label"))
        if label not in TEXTUAL_ADJUDICATION_LABELS:
            raise RuntimeError(
                f"Invalid textual adjudication rating/label for {variant_name}: "
                f"rating={payload.get('rating')!r} label={payload.get('label')!r}"
            )
        rating = TEXTUAL_ADJUDICATION_LABEL_SCORE[label]
        confidence = payload.get("confidence")
        try:
            normalized_confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            normalized_confidence = 0.5
        rationale = str(payload.get("rationale", "")).strip()
        evidence_summary = payload.get("evidence_summary", [])
        if not isinstance(evidence_summary, list):
            evidence_summary = [str(evidence_summary or "")]
        evidence_summary = [str(item).strip()[:280] for item in evidence_summary if str(item).strip()][:6]
        prompt_internal_errors = self._normalize_error_items(
            payload.get("prompt_internal_errors"),
            allowed_severities=ERROR_SEVERITIES,
        )
        prompt_external_errors = self._normalize_error_items(
            payload.get("prompt_external_errors"),
            allowed_severities=EXTERNAL_ERROR_SEVERITIES,
        )
        verification_uncertainties = self._normalize_uncertainty_items(payload.get("verification_uncertainties"))
        if apply_strict_guardrails:
            label, rationale, prompt_internal_errors, verification_uncertainties = self._apply_strict_guardrails(
                label=label,
                rationale=rationale,
                evidence_package=guardrail_evidence_package,
                prompt_internal_errors=prompt_internal_errors,
                verification_uncertainties=verification_uncertainties,
            )
            rating = TEXTUAL_ADJUDICATION_LABEL_SCORE[label]
        serialized_evidence = json.dumps(llm_evidence_package, ensure_ascii=False, sort_keys=True)
        return {
            "rating": rating,
            "label": label,
            "ordinal_score": rating,
            "prompt_variant": (
                self.human_prompt_variant
                if variant_name == "human"
                else DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT
            ),
            "confidence": round(normalized_confidence, 4),
            "rationale": rationale,
            "evidence_summary": evidence_summary,
            "verification_uncertainties": verification_uncertainties,
            "prompt_internal_errors": prompt_internal_errors,
            "prompt_external_errors": prompt_external_errors,
            "backend": self.client.metadata(backend_type=f"aggregate_textual_adjudication_{variant_name}"),
            "input_digest": {
                "case_label": case_label,
                "selected_target_count": len(selected_targets),
                "stage2_target_count": len(target_results),
                "image_count": len(image_paths or []),
                "evidence_sha256": hashlib.sha256(serialized_evidence.encode("utf-8")).hexdigest(),
                "evidence_chars": len(serialized_evidence),
            },
            "raw_response": payload,
        }

    def _apply_strict_guardrails(
        self,
        *,
        label: str,
        rationale: str,
        evidence_package: dict[str, Any],
        prompt_internal_errors: list[dict[str, str]],
        verification_uncertainties: list[dict[str, str]],
    ) -> tuple[str, str, list[dict[str, str]], list[dict[str, str]]]:
        profile = self._build_guardrail_profile(evidence_package)
        if (
            label != "EXACT"
            and profile["has_supported_decisive_exact_count"]
            and profile["all_focal_core_supported"]
            and not profile["has_hard_decisive_contradiction"]
            and not profile["has_decisive_unresolved_core"]
        ):
            guardrail_note = (
                "A prompt-central exact-count target is already resolved as supported by localized Stage 2 evidence. "
                "Missing segmentation or semantic candidate qualification is not required here and does not by itself "
                "justify downgrading below EXACT."
            )
            rationale = f"{rationale.rstrip()} {guardrail_note}".strip() if rationale else guardrail_note
            verification_uncertainties = self._merge_guardrail_uncertainties(
                verification_uncertainties=verification_uncertainties,
                profile=profile,
            )
            return "EXACT", rationale, [], verification_uncertainties
        if label == "EXACT" and profile["has_hard_decisive_contradiction"]:
            guardrail_note = (
                "A decisive focal clause is affirmatively contradicted by the verification evidence, "
                "so EXACT is not allowed under the strict rubric."
            )
            rationale = f"{rationale.rstrip()} {guardrail_note}".strip() if rationale else guardrail_note
            verification_uncertainties = self._merge_guardrail_uncertainties(
                verification_uncertainties=verification_uncertainties,
                profile=profile,
            )
            return "CLEAR_DEVIATION", rationale, prompt_internal_errors, verification_uncertainties
        if label == "EXACT" and profile["has_decisive_unresolved_core"]:
            guardrail_note = (
                "A decisive focal clause remains unresolved in the textual evidence package, "
                "so the strict evaluator cannot keep EXACT."
            )
            rationale = f"{rationale.rstrip()} {guardrail_note}".strip() if rationale else guardrail_note
            verification_uncertainties = self._merge_guardrail_uncertainties(
                verification_uncertainties=verification_uncertainties,
                profile=profile,
            )
            return "SLIGHT_DEVIATION", rationale, prompt_internal_errors, verification_uncertainties
        if (
            label in {"CLEAR_DEVIATION", "MISSING_OR_OPPOSITE"}
            and not profile["has_hard_decisive_contradiction"]
            and not profile["has_decisive_unresolved_core"]
            and profile["has_only_broad_unresolved_core"]
            and profile["stage1_score"] >= 0.45
            and profile["has_supported_context"]
        ):
            prompt_internal_errors = self._cap_internal_errors(
                prompt_internal_errors,
                capped_rank=TEXTUAL_ADJUDICATION_LABEL_RANK["SLIGHT_DEVIATION"],
            )
            verification_uncertainties = self._merge_guardrail_uncertainties(
                verification_uncertainties=verification_uncertainties,
                profile=profile,
            )
            guardrail_note = (
                "The remaining miss is only a broad-semantic unresolved target rather than a decisive contradiction, "
                "so the strict evaluator caps the downgrade at SLIGHT_DEVIATION."
            )
            rationale = f"{rationale.rstrip()} {guardrail_note}".strip() if rationale else guardrail_note
            return "SLIGHT_DEVIATION", rationale, prompt_internal_errors, verification_uncertainties
        return label, rationale, prompt_internal_errors, verification_uncertainties

    def _apply_human_guardrails(
        self,
        *,
        human: dict[str, Any],
        strict: dict[str, Any],
        evidence_package: dict[str, Any],
        aggregate_scores: dict[str, Any],
    ) -> dict[str, Any]:
        label = human.get("label")
        profile = self._build_guardrail_profile(evidence_package)
        if (
            label != "EXACT"
            and profile["has_supported_decisive_exact_count"]
            and profile["all_focal_core_supported"]
            and not profile["has_hard_decisive_contradiction"]
            and not profile["has_decisive_unresolved_core"]
        ):
            return self._rewrite_human_label(
                human=human,
                to_label="EXACT",
                note=(
                    "Human guardrail: a prompt-central exact-count target is already supported by localized Stage 2 "
                    "verification, and missing segmentation or semantic candidate qualification is not required on top "
                    "of that support."
                ),
                adjustment={
                    "rule": "human_supported_exact_count_stage2_to_exact",
                    "from_label": label,
                    "to_label": "EXACT",
                },
            )
        if (
            self.human_prompt_variant == "dominant_contrastive_then_miss_vs_limit_missing_gate_postprocess"
            and label == "CLEAR_DEVIATION"
            and strict.get("label") == "MISSING_OR_OPPOSITE"
            and profile["strong_decisive_contradiction_count"] >= 1
            and profile["focal_core_supported_count"] == 0
            and not profile["has_decisive_unresolved_core"]
        ):
            return self._rewrite_human_label(
                human=human,
                to_label="MISSING_OR_OPPOSITE",
                note=(
                    "Human guardrail: a focal/core decisive clause is strongly contradicted with no competing "
                    "supported focal/core evidence, and the strict adjudicator also resolves the case as "
                    "MISSING_OR_OPPOSITE."
                ),
                adjustment={
                    "rule": "human_clear_to_missing_on_strong_decisive_core_contradiction",
                    "from_label": label,
                    "to_label": "MISSING_OR_OPPOSITE",
                },
            )
        return human

    def _rewrite_human_label(
        self,
        *,
        human: dict[str, Any],
        to_label: str,
        note: str,
        adjustment: dict[str, Any],
    ) -> dict[str, Any]:
        updated = dict(human)
        rationale = str(updated.get("rationale", "")).strip()
        updated["label"] = to_label
        updated["rating"] = TEXTUAL_ADJUDICATION_LABEL_SCORE[to_label]
        updated["ordinal_score"] = TEXTUAL_ADJUDICATION_LABEL_SCORE[to_label]
        updated["rationale"] = f"{rationale.rstrip()} {note}".strip() if rationale else note
        adjustments = list(updated.get("postprocess_adjustments") or [])
        adjustments.append(adjustment)
        updated["postprocess_adjustments"] = adjustments
        return updated

    def _unresolved_target_profile(self, evidence_package: dict[str, Any]) -> tuple[int, bool, bool, int]:
        count = 0
        has_exact_count = False
        has_background_target = False
        high_confidence_contradiction_count = 0
        for payload in evidence_package.get("selected_targets", []):
            if not isinstance(payload, dict):
                continue
            result = payload.get("stage2_result")
            if not isinstance(result, dict):
                continue
            status = str(result.get("final_status", "")).strip().lower()
            confidence = self._safe_float(result.get("confidence"), default=0.0)
            if status == "contradicted" and confidence >= 0.75:
                high_confidence_contradiction_count += 1
            if status in {"uncertain", "partially_supported"}:
                count += 1
                target_type = str(payload.get("target_type", "")).strip().lower()
                if target_type == "exact_count" or payload.get("expected_count") is not None:
                    has_exact_count = True
                summary = str(payload.get("summary", "")).strip().lower()
                if target_type == "global_composition" or "background" in summary or "pure black" in summary:
                    has_background_target = True
        return count, has_exact_count, has_background_target, high_confidence_contradiction_count

    def _build_guardrail_profile(self, evidence_package: dict[str, Any]) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        for payload in evidence_package.get("selected_targets", []):
            if not isinstance(payload, dict):
                continue
            result = payload.get("stage2_result")
            if not isinstance(result, dict):
                continue
            summary = str(payload.get("summary", "")).strip()
            status = str(result.get("final_status", "")).strip().lower()
            confidence = self._safe_float(result.get("confidence"), default=0.0)
            is_focal_core = (
                str(payload.get("focality", "")).strip().lower() == "focal"
                and str(payload.get("evidence_role", "")).strip().lower() == "core"
            )
            decisive = self._is_decisive_target_payload(payload)
            broad_semantic = self._looks_broad_semantic_summary(summary)
            soft_contradiction = (
                is_focal_core
                and status == "contradicted"
                and broad_semantic
                and not decisive
                and not bool(payload.get("strict_needed"))
                and confidence < 0.88
            )
            entries.append(
                {
                    "summary": summary,
                    "status": status,
                    "confidence": confidence,
                    "is_focal_core": is_focal_core,
                    "decisive": decisive,
                    "is_exact_count": bool(payload.get("expected_count") is not None or str(payload.get("target_type", "")).strip().lower() == "exact_count"),
                    "soft_contradiction": soft_contradiction,
                    "broad_semantic": broad_semantic,
                    "target_label": self._guardrail_target_label(payload),
                    "rationale": str(result.get("rationale", "")).strip(),
                }
            )
        focal_core_entries = [entry for entry in entries if entry["is_focal_core"]]
        unresolved_entries = [
            entry
            for entry in entries
            if entry["is_focal_core"]
            and (entry["status"] in {"uncertain", "partially_supported"} or entry["soft_contradiction"])
        ]
        focal_core_supported_entries = [
            entry
            for entry in entries
            if entry["is_focal_core"]
            and entry["status"] == "supported"
            and entry["confidence"] >= 0.72
        ]
        strong_decisive_contradiction_entries = [
            entry
            for entry in entries
            if entry["is_focal_core"]
            and entry["decisive"]
            and entry["status"] == "contradicted"
            and not entry["soft_contradiction"]
            and entry["confidence"] >= 0.82
        ]
        return {
            "stage1_score": self._safe_float(
                ((evidence_package.get("stage1_review") or {}).get("overall_alignment_score")),
                default=0.5,
            ),
            "decisive_contradiction_count": sum(
                1
                for entry in entries
                if entry["is_focal_core"]
                and entry["decisive"]
                and entry["status"] == "contradicted"
                and not entry["soft_contradiction"]
                and entry["confidence"] >= 0.72
            ),
            "has_hard_decisive_contradiction": any(
                entry["is_focal_core"]
                and entry["decisive"]
                and entry["status"] == "contradicted"
                and not entry["soft_contradiction"]
                and entry["confidence"] >= 0.72
                for entry in entries
            ),
            "has_supported_decisive_exact_count": any(
                entry["is_focal_core"]
                and entry["decisive"]
                and entry["is_exact_count"]
                and entry["status"] == "supported"
                and entry["confidence"] >= 0.72
                for entry in entries
            ),
            "has_decisive_unresolved_core": any(entry["decisive"] for entry in unresolved_entries),
            "has_only_broad_unresolved_core": bool(unresolved_entries)
            and all((not entry["decisive"]) and entry["broad_semantic"] for entry in unresolved_entries),
            "has_supported_context": any(
                entry["status"] in {"supported", "partially_supported"} for entry in entries
            ),
            "focal_core_supported_count": len(focal_core_supported_entries),
            "strong_decisive_contradiction_count": len(strong_decisive_contradiction_entries),
            "all_focal_core_supported": bool(focal_core_entries)
            and all(entry["status"] == "supported" for entry in focal_core_entries),
            "unresolved_entries": unresolved_entries,
        }

    def _is_decisive_target_payload(self, payload: dict[str, Any]) -> bool:
        target_type = str(payload.get("target_type", "")).strip().lower()
        summary = re.sub(r"[^a-z0-9]+", " ", str(payload.get("summary", "")).strip().lower())
        if payload.get("expected_text"):
            return True
        if payload.get("expected_count") is not None:
            return True
        if target_type == "exact_count":
            return True
        decisive_patterns = (
            "smaller than",
            "larger than",
            "bigger than",
            "more than",
            "less than",
            "before",
            "after",
            "order",
            "sequence",
            "shared",
            "same ",
            "single ",
            "separate ",
            "only ",
            "empty",
            "none ",
            " all ",
            "instead of",
            "replaced",
            "replacement",
            "becomes",
            "turns into",
            "transformed",
            "silhouette",
            "outline",
            "cut open",
            "embedded",
            "inserted",
            "inset",
            "outside",
            "out of",
            "pulled out from",
            "removed from",
            "comes from",
            "character",
            "text ",
            "spelled",
            "letter",
            "symbol",
            "logo",
        )
        return any(pattern in f" {summary} " for pattern in decisive_patterns)

    def _cap_internal_errors(
        self,
        prompt_internal_errors: list[dict[str, str]],
        *,
        capped_rank: int,
    ) -> list[dict[str, str]]:
        capped_severity = self._severity_for_rank(capped_rank)
        normalized: list[dict[str, str]] = []
        for item in prompt_internal_errors:
            updated = dict(item)
            if updated.get("severity") in {"CLEAR", "FATAL"}:
                updated["severity"] = capped_severity
            normalized.append(updated)
        return normalized

    def _merge_guardrail_uncertainties(
        self,
        *,
        verification_uncertainties: list[dict[str, str]],
        profile: dict[str, Any],
    ) -> list[dict[str, str]]:
        merged = list(verification_uncertainties)
        seen = {
            (str(item.get("target", "")).strip().upper(), str(item.get("description", "")).strip())
            for item in merged
        }
        for entry in profile.get("unresolved_entries", []):
            target = str(entry.get("target_label") or "MAINOBJ")
            rationale = str(entry.get("rationale", "")).strip()
            description = (rationale or f"{entry.get('summary', 'Core target')} remained unresolved.")[:220]
            key = (target, description)
            if key in seen:
                continue
            merged.append({"target": target, "description": description})
            seen.add(key)
            if len(merged) >= 6:
                break
        return merged

    def _severity_for_rank(self, rank: int) -> str:
        if rank <= TEXTUAL_ADJUDICATION_LABEL_RANK["SLIGHT_DEVIATION"]:
            return "SLIGHT"
        if rank == TEXTUAL_ADJUDICATION_LABEL_RANK["CLEAR_DEVIATION"]:
            return "CLEAR"
        return "FATAL"

    def _guardrail_target_label(self, payload: dict[str, Any]) -> str:
        target_type = str(payload.get("target_type", "")).strip().lower()
        summary = str(payload.get("summary", "")).strip().lower()
        if payload.get("expected_text"):
            return "SYMBOL"
        if target_type == "exact_count":
            return "NUMBER"
        if target_type == "key_relation":
            return "RELATION"
        if target_type == "supporting_detail":
            return "PART"
        relation_like_keywords = (
            "floating",
            "suspended",
            "handstand",
            "feeding",
            "pressing",
            "reaches into",
            "scoop",
            "embedded",
            "inserted",
            "inset",
            "bigger than",
            "smaller than",
            "larger than",
            "typing",
        )
        if any(keyword in summary for keyword in relation_like_keywords):
            return "RELATION"
        return "MAINOBJ"

    def _looks_broad_semantic_summary(self, summary: str) -> bool:
        lowered = str(summary or "").strip().lower()
        if not lowered:
            return False
        patterns = (
            "feeding",
            "pressing",
            "reaches into",
            "scoop",
            "embedded",
            "inserted",
            "inset",
            "floating",
            "suspended in the air",
            "handstand",
            "typing",
            "ribbon-like",
            "striped",
            "shaped like",
        )
        return any(pattern in lowered for pattern in patterns)

    def _safe_float(self, value: Any, *, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _safe_int(self, value: Any) -> int | None:
        try:
            numeric = int(value)
        except (TypeError, ValueError):
            return None
        return numeric if numeric in PREDICTABLE_RATINGS else None

    def _coarse_alignment_band(self, score: float) -> str:
        if score >= 0.9:
            return "very_high"
        if score >= 0.75:
            return "high"
        if score >= 0.5:
            return "mixed"
        return "low"

    def _coarse_confidence_band(self, confidence: float) -> str:
        if confidence >= 0.8:
            return "high"
        if confidence >= 0.6:
            return "medium"
        return "low"

    def _normalize_uncertainty_items(self, payload: Any) -> list[dict[str, str]]:
        if not isinstance(payload, list):
            return []
        normalized: list[dict[str, str]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            target = self._normalize_error_target(item.get("target"))
            description = str(item.get("description", "")).strip()
            if not (target and description):
                continue
            normalized.append(
                {
                    "target": target,
                    "description": description[:220],
                }
            )
            if len(normalized) >= 6:
                break
        return normalized

    def _normalize_error_items(
        self,
        payload: Any,
        *,
        allowed_severities: set[str],
    ) -> list[dict[str, str]]:
        if not isinstance(payload, list):
            return []
        normalized: list[dict[str, str]] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            target = self._normalize_error_target(item.get("target"))
            severity = self._normalize_error_severity(item.get("severity"), allowed_severities=allowed_severities)
            error_type = self._normalize_error_type(item.get("type"))
            description = str(item.get("description", "")).strip()
            if not (target and severity and error_type and description):
                continue
            normalized.append(
                {
                    "target": target,
                    "severity": severity,
                    "type": error_type,
                    "description": description[:220],
                }
            )
            if len(normalized) >= 6:
                break
        return normalized

    def _normalize_error_target(self, value: Any) -> str | None:
        text = str(value or "").strip().upper()
        if text in ERROR_TARGET_ALIASES:
            text = ERROR_TARGET_ALIASES[text]
        if text in ERROR_TARGET_LABELS:
            return text
        return None

    def _normalize_error_severity(self, value: Any, *, allowed_severities: set[str]) -> str | None:
        text = str(value or "").strip().upper()
        if text in ERROR_SEVERITY_ALIASES:
            text = ERROR_SEVERITY_ALIASES[text]
        if text in allowed_severities:
            return text
        return None

    def _normalize_error_type(self, value: Any) -> str | None:
        text = str(value or "").strip().upper()
        if text in ERROR_TYPE_ALIASES:
            text = ERROR_TYPE_ALIASES[text]
        if text in ERROR_TYPES:
            return text
        return None

    def _build_evidence_package(
        self,
        *,
        case_label: str,
        benchmark_row: Any,
        stage1_review: HolisticReview,
        selected_targets: list[VerificationTarget],
        target_results: list[TargetVerificationResult],
        stage1_metadata: dict[str, Any],
        aggregate_scores: dict[str, Any],
    ) -> dict[str, Any]:
        result_map = {result.target_id: result for result in target_results}
        return {
            "schema_version": "textual_adjudication_input.v3",
            "case_label": case_label,
            "benchmark_row": {
                "testcase_id": getattr(benchmark_row, "testcase_id", None),
                "row_id": getattr(benchmark_row, "row_id", None),
                "caption": getattr(benchmark_row, "caption", ""),
                "model": getattr(benchmark_row, "model", None),
                "image_path": getattr(benchmark_row, "image_path", ""),
            },
            "stage1_review": {
                "overall_alignment_label": stage1_review.overall_alignment_label,
                "overall_alignment_score": round(float(stage1_review.overall_alignment_score), 4),
                "overall_rationale": stage1_review.overall_rationale,
                "major_matches": stage1_review.major_matches[:6],
                "major_mismatches": stage1_review.major_mismatches[:6],
                "suspicious_areas": stage1_review.suspicious_areas[:6],
                "uncertain_areas": stage1_review.uncertain_areas[:6],
            },
            "stage1_targeting": {
                "selected_target_count": len(selected_targets),
                "direct_resolution": self._serialize_direct_resolution(
                    stage1_metadata.get("direct_resolution")
                ),
            },
            "selected_targets": [
                self._serialize_target(target=target, result=result_map.get(target.target_id))
                for target in selected_targets
            ],
        }

    def _build_strict_llm_evidence_package(self, evidence_package: dict[str, Any]) -> dict[str, Any]:
        prompt = str(((evidence_package.get("benchmark_row") or {}).get("caption")) or "").strip()
        stage1_review = evidence_package.get("stage1_review") or {}
        stage1_score = self._safe_float(stage1_review.get("overall_alignment_score"), default=0.5)
        return {
            "prompt": prompt,
            "stage1_review": {
                "overall_alignment_label": str(stage1_review.get("overall_alignment_label", "")).strip(),
                "overall_alignment_confidence_band": self._coarse_alignment_band(stage1_score),
                "overall_rationale": str(stage1_review.get("overall_rationale", "")).strip(),
                "major_matches": [
                    str(item).strip()
                    for item in stage1_review.get("major_matches", [])
                    if str(item).strip()
                ][:6],
                "major_mismatches": [
                    str(item).strip()
                    for item in stage1_review.get("major_mismatches", [])
                    if str(item).strip()
                ][:6],
                "suspicious_areas": [
                    str(item).strip()
                    for item in stage1_review.get("suspicious_areas", [])
                    if str(item).strip()
                ][:6],
                "uncertain_areas": [
                    str(item).strip()
                    for item in stage1_review.get("uncertain_areas", [])
                    if str(item).strip()
                ][:6],
            },
            "selected_targets": [
                self._serialize_target_for_llm(target_payload)
                for target_payload in evidence_package.get("selected_targets", [])
                if isinstance(target_payload, dict)
            ],
        }

    def _build_human_llm_evidence_package(self, evidence_package: dict[str, Any]) -> dict[str, Any]:
        prompt = str(((evidence_package.get("benchmark_row") or {}).get("caption")) or "").strip()
        stage1_review = evidence_package.get("stage1_review") or {}
        return {
            "prompt": prompt,
            "stage1_background": {
                "major_matches": [
                    str(item).strip()
                    for item in stage1_review.get("major_matches", [])
                    if str(item).strip()
                ][:6],
                "major_mismatches": [
                    str(item).strip()
                    for item in stage1_review.get("major_mismatches", [])
                    if str(item).strip()
                ][:6],
                "uncertain_areas": [
                    str(item).strip()
                    for item in stage1_review.get("uncertain_areas", [])
                    if str(item).strip()
                ][:6],
            },
            "selected_targets": [
                self._serialize_target_for_human_llm(target_payload)
                for target_payload in evidence_package.get("selected_targets", [])
                if isinstance(target_payload, dict)
            ],
        }

    def _human_image_paths(self, benchmark_row: Any) -> list[str] | None:
        image_path = str(getattr(benchmark_row, "image_path", "") or "").strip()
        if not image_path:
            return None
        return [image_path]

    def _serialize_stage1_targeting_for_llm(
        self, evidence_package: dict[str, Any]
    ) -> dict[str, Any] | None:
        stage1_targeting = evidence_package.get("stage1_targeting") or {}
        if not isinstance(stage1_targeting, dict):
            return None
        direct_resolution = stage1_targeting.get("direct_resolution") or {}
        if not isinstance(direct_resolution, dict):
            return None
        enabled = bool(direct_resolution.get("enabled"))
        reason_code = str(direct_resolution.get("reason_code", "")).strip()
        rationale = str(direct_resolution.get("rationale", "")).strip()
        blocked_by = [
            str(item).strip()
            for item in direct_resolution.get("blocked_by", [])
            if str(item).strip()
        ][:8]
        suggested_label = normalize_legacy_label(
            direct_resolution.get("suggested_label", direct_resolution.get("suggested_rating"))
        ) or ""
        if not enabled and not rationale and not blocked_by and reason_code in {"", "needs_stage2"}:
            return None
        return {
            "direct_resolution": {
                "enabled": enabled,
                "suggested_label": suggested_label,
                "reason_code": reason_code,
                "rationale": rationale[:500],
                "blocked_by": blocked_by,
            }
        }

    def _serialize_target_for_llm(self, payload: dict[str, Any]) -> dict[str, Any]:
        target_payload: dict[str, Any] = {
            "summary": str(payload.get("summary", "")).strip(),
            "target_type": str(payload.get("target_type", "")).strip(),
            "focality": str(payload.get("focality", "")).strip(),
            "evidence_role": str(payload.get("evidence_role", "")).strip(),
        }
        if payload.get("expected_count") is not None:
            target_payload["expected_count"] = payload.get("expected_count")
        expected_text = str(payload.get("expected_text", "")).strip()
        if expected_text:
            target_payload["expected_text"] = expected_text
        contrastive_alternatives = [
            str(item).strip()
            for item in payload.get("contrastive_alternatives", [])
            if str(item).strip()
        ][:3]
        if contrastive_alternatives:
            target_payload["contrastive_alternatives"] = contrastive_alternatives
        result = payload.get("stage2_result")
        if isinstance(result, dict):
            confidence = self._safe_float(result.get("confidence"), default=0.5)
            stage2_result = {
                "final_status": str(result.get("final_status", "")).strip(),
                "confidence_band": self._coarse_confidence_band(confidence),
                "rationale": str(result.get("rationale", "")).strip()[:600],
                "evidence_summary": [
                    str(item).strip()
                    for item in result.get("evidence_summary", [])
                    if str(item).strip()
                ][:6],
                "timed_out": bool(result.get("timed_out")),
                "termination_reason": str(result.get("termination_reason", "")).strip(),
            }
            count_summary = result.get("count_summary")
            if isinstance(count_summary, dict) and count_summary:
                stage2_result["count_summary"] = dict(count_summary)
            target_payload["stage2_result"] = stage2_result
        else:
            target_payload["stage2_result"] = None
        return target_payload

    def _serialize_target_for_human_llm(self, payload: dict[str, Any]) -> dict[str, Any]:
        target_payload: dict[str, Any] = {
            "summary": str(payload.get("summary", "")).strip(),
            "target_type": str(payload.get("target_type", "")).strip(),
            "focality": str(payload.get("focality", "")).strip(),
            "evidence_role": str(payload.get("evidence_role", "")).strip(),
        }
        if payload.get("expected_count") is not None:
            target_payload["expected_count"] = payload.get("expected_count")
        expected_text = str(payload.get("expected_text", "")).strip()
        if expected_text:
            target_payload["expected_text"] = expected_text
        contrastive_alternatives = [
            str(item).strip()
            for item in payload.get("contrastive_alternatives", [])
            if str(item).strip()
        ][:3]
        if contrastive_alternatives:
            target_payload["contrastive_alternatives"] = contrastive_alternatives
        result = payload.get("stage2_result")
        if isinstance(result, dict):
            confidence = self._safe_float(result.get("confidence"), default=0.5)
            stage2_outcome = {
                "final_status": str(result.get("final_status", "")).strip(),
                "confidence_band": self._coarse_confidence_band(confidence),
                "rationale": str(result.get("rationale", "")).strip()[:600],
                "evidence_summary": [
                    str(item).strip()
                    for item in result.get("evidence_summary", [])
                    if str(item).strip()
                ][:6],
                "timed_out": bool(result.get("timed_out")),
                "termination_reason": str(result.get("termination_reason", "")).strip(),
                "evidence_quality": str(result.get("evidence_quality", "")).strip(),
                "evidence_sources": [
                    str(item).strip()
                    for item in result.get("evidence_sources", [])
                    if str(item).strip()
                ][:8],
            }
            count_summary = result.get("count_summary")
            if isinstance(count_summary, dict) and count_summary:
                stage2_outcome["count_summary"] = dict(count_summary)
            target_payload["stage2_outcome"] = stage2_outcome
            target_payload["tool_evidence"] = self._summarize_tool_evidence(result.get("tool_traces", []))
        else:
            target_payload["stage2_outcome"] = None
            target_payload["tool_evidence"] = []
        return target_payload

    def _summarize_tool_evidence(self, traces: list[ToolTrace]) -> list[dict[str, Any]]:
        informative: list[dict[str, Any]] = []
        limitation_counts: dict[tuple[str, str], int] = {}

        for trace in traces:
            informative_item = self._tool_evidence_item_from_trace(trace)
            if informative_item is not None:
                informative.append(informative_item)
                continue
            limitation_key = self._tool_limitation_key(trace)
            if limitation_key is not None:
                limitation_counts[limitation_key] = limitation_counts.get(limitation_key, 0) + 1

        limitation_items: list[dict[str, Any]] = []
        for (source, summary), count in sorted(limitation_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1])):
            limitation_items.append(
                {
                    "source": source,
                    "status": "error",
                    "summary": self._truncate(
                        f"{summary} Repeated {count} time(s)." if count > 1 else summary,
                        220,
                    ),
                }
            )
            if len(limitation_items) >= 2:
                break

        combined = informative[:5]
        for item in limitation_items:
            if len(combined) >= 5:
                break
            combined.append(item)
        return combined

    def _tool_evidence_item_from_trace(self, trace: ToolTrace) -> dict[str, Any] | None:
        source = self._tool_evidence_source(trace)
        response = trace.response if isinstance(trace.response, dict) else {}
        if self._is_finalize_trace(trace):
            summary = self._finalize_summary(trace)
            if not summary:
                return None
            item: dict[str, Any] = {
                "source": "finalize",
                "status": str(trace.status or "ok").strip() or "ok",
                "summary": summary,
            }
            verdict = self._normalize_trace_verdict(response.get("final_status"))
            if verdict:
                item["verdict"] = verdict
            confidence = self._maybe_confidence(response.get("confidence"))
            if confidence is not None:
                item["confidence"] = confidence
            return item

        if str(trace.status or "").strip().lower() != "ok":
            return None
        if not source:
            return None

        summary = self._trace_summary(trace)
        verdict = self._normalize_trace_verdict(response.get("verdict"))
        if not verdict:
            verdict = self._normalize_trace_verdict(response.get("final_status"))
        confidence = self._maybe_confidence(response.get("confidence"))
        if not summary and verdict is None:
            return None

        item = {
            "source": source,
            "status": "ok",
            "summary": summary or f"{source} produced an informative result.",
        }
        if verdict:
            item["verdict"] = verdict
        if confidence is not None:
            item["confidence"] = confidence
        return item

    def _tool_limitation_key(self, trace: ToolTrace) -> tuple[str, str] | None:
        source = self._tool_evidence_source(trace)
        if not source or self._is_finalize_trace(trace):
            return None
        status = str(trace.status or "").strip().lower()
        if status in {"", "ok"}:
            return None
        response = trace.response if isinstance(trace.response, dict) else {}
        summary = self._trace_summary(trace)
        if not summary:
            if status == "timeout":
                summary = f"{source} timed out before producing usable evidence."
            elif status == "invalid_request":
                summary = f"{source} could not run because the request was invalid or missing prerequisites."
            else:
                summary = f"{source} failed before producing usable evidence."
        return "tool_limitation", self._truncate(summary, 180)

    def _tool_evidence_source(self, trace: ToolTrace) -> str:
        action = str(trace.action or "").strip().lower()
        expert_name = str(trace.expert_name or "").strip().lower()
        if self._is_finalize_trace(trace):
            return "finalize"
        if expert_name in {"crop_vlm", "geometry", "depth", "text_exact", "sam3"}:
            return expert_name
        if expert_name in {"groundingdino", "grounder"} or action == "call_grounder":
            return "groundingdino"
        if action == "call_text":
            return "text_exact"
        if action == "call_geometry":
            return "geometry"
        if action == "call_depth":
            return "depth"
        if action == "call_crop_vlm":
            return "crop_vlm"
        if action == "call_sam3":
            return "sam3"
        return expert_name or action

    def _is_finalize_trace(self, trace: ToolTrace) -> bool:
        response = trace.response if isinstance(trace.response, dict) else {}
        action_type = str(response.get("action_type", "")).strip().lower()
        return action_type == "finalize"

    def _finalize_summary(self, trace: ToolTrace) -> str:
        response = trace.response if isinstance(trace.response, dict) else {}
        evidence_summary = response.get("evidence_summary")
        if isinstance(evidence_summary, list):
            joined = " ".join(str(item).strip() for item in evidence_summary if str(item).strip())
            if joined:
                return self._truncate(joined, 220)
        if isinstance(evidence_summary, str) and evidence_summary.strip():
            return self._truncate(evidence_summary.strip(), 220)
        rationale = str(response.get("rationale", "")).strip()
        if rationale:
            return self._truncate(rationale, 220)
        justification = str(response.get("justification", "")).strip()
        if justification:
            return self._truncate(justification, 220)
        return ""

    def _trace_summary(self, trace: ToolTrace) -> str:
        response = trace.response if isinstance(trace.response, dict) else {}
        request = trace.request if isinstance(trace.request, dict) else {}

        for key in ("summary", "answer"):
            value = str(response.get(key, "")).strip()
            if value:
                return self._truncate(value, 220)

        evidence_summary = response.get("evidence_summary")
        if isinstance(evidence_summary, list):
            joined = " ".join(str(item).strip() for item in evidence_summary if str(item).strip())
            if joined:
                return self._truncate(joined, 220)
        elif isinstance(evidence_summary, str) and evidence_summary.strip():
            return self._truncate(evidence_summary.strip(), 220)

        selected_option = str(response.get("selected_option", "")).strip()
        if selected_option:
            question = ""
            crop_query = request.get("crop_query")
            if isinstance(crop_query, dict):
                question = str(crop_query.get("question", "")).strip()
            if question:
                return self._truncate(f"{question} Selected option: {selected_option}.", 220)
            return self._truncate(f"Selected option: {selected_option}.", 220)

        rationale = str(response.get("rationale", "")).strip()
        if rationale:
            return self._truncate(rationale, 220)

        geometry_query = request.get("geometry_query")
        if isinstance(geometry_query, dict):
            op = str(geometry_query.get("op", "")).strip()
            if op:
                return self._truncate(f"Geometry check ran for `{op}`.", 220)

        depth_query = request.get("depth_query")
        if isinstance(depth_query, dict):
            op = str(depth_query.get("op", "")).strip()
            if op:
                return self._truncate(f"Depth check ran for `{op}`.", 220)

        text_query = request.get("text_query")
        if isinstance(text_query, dict):
            expected_text = str(text_query.get("expected_text", "")).strip()
            if expected_text:
                return self._truncate(f"Text check targeted `{expected_text}`.", 220)
        return ""

    def _normalize_trace_verdict(self, value: Any) -> str | None:
        text = str(value or "").strip().lower()
        if text in {"supported", "contradicted", "uncertain"}:
            return text
        if text == "partially_supported":
            return "uncertain"
        return None

    def _maybe_confidence(self, value: Any) -> float | None:
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        return round(max(0.0, min(1.0, numeric)), 4)

    def _truncate(self, text: str, limit: int) -> str:
        normalized = re.sub(r"\s+", " ", str(text or "").strip())
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 3].rstrip() + "..."

    def _serialize_direct_resolution(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            return {
                "enabled": False,
                "suggested_rating": None,
                "suggested_label": "",
                "reason_code": "needs_stage2",
                "rationale": "",
                "blocked_by": [],
            }
        suggested_rating = self._safe_int(payload.get("suggested_rating"))
        if suggested_rating is None:
            suggested_rating = self._safe_int(legacy_label_to_rating(payload.get("suggested_label")))
        return {
            "enabled": bool(payload.get("enabled")),
            "suggested_rating": suggested_rating,
            "suggested_label": normalize_legacy_label(payload.get("suggested_label", suggested_rating)) or "",
            "reason_code": str(payload.get("reason_code", "")).strip(),
            "rationale": str(payload.get("rationale", "")).strip()[:500],
            "blocked_by": [
                str(item).strip()
                for item in payload.get("blocked_by", [])
                if str(item).strip()
            ][:8],
        }

    def _serialize_target(
        self,
        *,
        target: VerificationTarget,
        result: TargetVerificationResult | None,
    ) -> dict[str, Any]:
        payload = {
            "target_id": target.target_id,
            "summary": target.summary,
            "target_type": target.target_type,
            "polarity": target.polarity,
            "priority": target.priority,
            "focality": target.focality,
            "evidence_role": target.evidence_role,
            "strict_needed": bool(target.strict_needed),
            "exactness_level": target.exactness_level,
            "stage1_status": target.stage1_status,
            "verification_mode": target.verification_mode,
            "expected_count": target.expected_count,
            "expected_text": target.expected_text,
            "contrastive_alternatives": target.contrastive_alternatives[:3],
        }
        if result is None:
            payload["stage2_result"] = None
            return payload
        payload["stage2_result"] = {
            "final_status": result.final_status,
            "confidence": round(float(result.confidence), 4),
            "rationale": result.rationale[:600],
            "evidence_summary": [str(item).strip()[:220] for item in result.evidence_summary[:6]],
            "correction_score": round(float(result.correction_score), 4),
            "timed_out": bool(result.timed_out),
            "termination_reason": result.termination_reason,
            "elapsed_seconds": round(float(result.elapsed_seconds), 3),
            "coverage": round(float(result.coverage), 4),
            "evidence_quality": result.evidence_quality,
            "evidence_sources": [str(item).strip() for item in result.evidence_sources[:8]],
            "budgets_used": dict(result.budgets_used),
            "count_summary": dict(result.count_summary),
            "trace_highlights": self._summarize_tool_traces(result.tool_traces),
        }
        return payload

    def _summarize_tool_traces(self, traces: list[ToolTrace]) -> list[str]:
        highlights: list[str] = []
        for trace in traces:
            summary = self._summarize_tool_trace(trace)
            if not summary:
                continue
            if highlights and highlights[-1] == summary:
                continue
            highlights.append(summary)
        if len(highlights) <= 6:
            return highlights
        return highlights[:3] + ["..."] + highlights[-2:]

    def _summarize_tool_trace(self, trace: ToolTrace) -> str:
        request_bits: list[str] = []
        response_bits: list[str] = []
        query_phrase = str(trace.request.get("query_phrase", "")).strip()
        if query_phrase:
            request_bits.append(f"query={query_phrase[:80]}")
        crop_query = trace.request.get("crop_query")
        if isinstance(crop_query, dict):
            question = str(crop_query.get("question", "")).strip()
            if question:
                request_bits.append(f"crop_q={question[:100]}")
        geometry_query = trace.request.get("geometry_query")
        if isinstance(geometry_query, dict):
            op = str(geometry_query.get("op", "")).strip()
            if op:
                request_bits.append(f"geometry={op}")
        depth_query = trace.request.get("depth_query")
        if isinstance(depth_query, dict):
            op = str(depth_query.get("op", "")).strip()
            if op:
                request_bits.append(f"depth={op}")
        text_query = trace.request.get("text_query")
        if isinstance(text_query, dict):
            expected_text = str(text_query.get("expected_text", "")).strip()
            if expected_text:
                request_bits.append(f"text={expected_text[:60]}")

        for key in ("selected_option", "verdict", "final_status", "summary", "answer"):
            value = trace.response.get(key)
            text = str(value).strip()
            if text:
                response_bits.append(f"{key}={text[:120]}")
                break
        confidence = trace.response.get("confidence")
        if isinstance(confidence, (int, float)):
            response_bits.append(f"conf={float(confidence):.2f}")
        evidence_summary = trace.response.get("evidence_summary")
        if isinstance(evidence_summary, list) and evidence_summary:
            response_bits.append(f"evidence={str(evidence_summary[0])[:120]}")
        elif isinstance(evidence_summary, str) and evidence_summary.strip():
            response_bits.append(f"evidence={evidence_summary[:120]}")
        rationale = str(trace.response.get("rationale", "")).strip()
        if not response_bits and rationale:
            response_bits.append(f"rationale={rationale[:120]}")
        if not request_bits and not response_bits:
            return ""
        request_text = " ".join(request_bits)
        response_text = " | ".join(response_bits)
        left = f"{trace.action}:{trace.expert_name}"
        middle = f" [{request_text}]" if request_text else ""
        right = f" -> {response_text}" if response_text else ""
        return f"{left}{middle}{right}"
