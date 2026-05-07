from __future__ import annotations

from autoeval.common.ratings import RATING_TO_LEGACY_LABEL, normalize_rating
from autoeval.stage1.schemas import HolisticReview, TargetVerificationResult, VerificationTarget, status_score


QUALITY_FACTORS = {
    "full_image_only": 0.55,
    "localized_single_tool": 0.82,
    "localized_multi_tool": 1.0,
    "localized_plus_geometry": 1.05,
}


def _priority_weight(priority: str) -> float:
    return {"critical": 1.4, "high": 1.2, "medium": 1.0, "low": 0.8}.get(priority, 1.0)


class ScoreAggregator:
    def aggregate(
        self,
        *,
        stage1_review: HolisticReview,
        selected_targets: list[VerificationTarget],
        target_results: list[TargetVerificationResult],
        stage1_metadata: dict[str, object] | None = None,
    ) -> dict:
        direct_resolution = self._coerce_direct_resolution(stage1_metadata or {})
        if not selected_targets:
            if not direct_resolution.get("enabled"):
                raise RuntimeError("Aggregate requires either selected Stage 2 targets or an enabled direct_resolution path.")
            return self._aggregate_direct_resolution(
                stage1_review=stage1_review,
                direct_resolution=direct_resolution,
            )
        result_map = {result.target_id: result for result in target_results}
        entries = []
        mandatory_focus_scores: dict[str, list[float]] = {"explicit_count": [], "ood_antifact": []}
        weighted_scores = []
        weighted_ood_scores = []
        weighted_focal_scores = []
        weighted_supporting_scores = []
        weighted_core_scores = []
        weighted_disambiguation_scores = []
        weighted_coverages = []

        for target in selected_targets:
            result = result_map.get(target.target_id)
            weight = _priority_weight(target.priority)
            if result is None:
                adjusted_score = 0.5
                coverage = 0.0
                evidence_quality = "full_image_only"
            else:
                adjusted_score = self._quality_adjusted_score(
                    base_score=status_score(result.final_status),
                    evidence_quality=result.evidence_quality,
                )
                coverage = result.coverage * min(1.0, QUALITY_FACTORS.get(result.evidence_quality, 1.0))
                evidence_quality = result.evidence_quality
            entries.append(
                {
                    "target": target,
                    "result": result,
                    "weight": weight,
                    "score": adjusted_score,
                    "coverage": coverage,
                    "evidence_quality": evidence_quality,
                }
            )
            weighted_scores.append((weight, adjusted_score))
            if self._is_focal_target(target):
                weighted_focal_scores.append((weight, adjusted_score))
            else:
                weighted_supporting_scores.append((weight, adjusted_score))
            if self._is_core_target(target):
                weighted_core_scores.append((weight, adjusted_score))
            if self._is_disambiguation_target(target):
                weighted_disambiguation_scores.append((weight, adjusted_score))
            weighted_coverages.append((weight, coverage))
            if target.polarity in {"OOD", "ANTIFACT"} or target.target_type == "counterfactual_focal":
                weighted_ood_scores.append((weight, adjusted_score))
            for focus in self._mandatory_focus_keys(target):
                mandatory_focus_scores[focus].append(adjusted_score)

        strict_target_score = self._weighted_average(weighted_scores, default=0.5)
        focal_target_score = self._weighted_average(weighted_focal_scores, default=strict_target_score)
        supporting_target_score = self._weighted_average(weighted_supporting_scores, default=strict_target_score)
        core_target_score = self._weighted_average(weighted_core_scores, default=focal_target_score)
        disambiguation_target_score = self._weighted_average(
            weighted_disambiguation_scores,
            default=core_target_score,
        )
        ood_target_score = self._weighted_average(weighted_ood_scores, default=0.5)
        coverage = self._weighted_average(weighted_coverages, default=0.0)
        overall_score = stage1_review.overall_alignment_score
        explicit_count_score = self._focus_average(mandatory_focus_scores["explicit_count"])
        ood_focus_score = self._focus_average(mandatory_focus_scores["ood_antifact"])
        decisive_clause_score = self._focus_average(
            [entry["score"] for entry in entries if self._is_decisive_target(entry["target"])]
        )

        if ood_focus_score is not None:
            weights = {
                "overall": 0.25,
                "focal": 0.42,
                "supporting": 0.05,
                "strict": 0.08,
                "ood": 0.12,
                "coverage": 0.08,
            }
        else:
            weights = {
                "overall": 0.34,
                "focal": 0.46,
                "supporting": 0.06,
                "strict": 0.08,
                "ood": 0.0,
                "coverage": 0.06,
            }

        contradiction_penalty = min(0.36, self._contradiction_penalty(entries=entries))
        focal_correction = weights["focal"] * focal_target_score
        supporting_correction = weights["supporting"] * supporting_target_score
        strict_correction = weights["strict"] * strict_target_score
        ood_correction = weights["ood"] * ood_target_score
        coverage_correction = weights["coverage"] * coverage
        explicit_count_penalty = (
            0.18 * ((1.0 - explicit_count_score) ** 1.2)
            if explicit_count_score is not None
            else 0.0
        )
        ood_focus_penalty = (
            0.20 * ((1.0 - ood_focus_score) ** 1.2)
            if ood_focus_score is not None
            else 0.0
        )
        blended_score = (
            (weights["overall"] * overall_score)
            + focal_correction
            + supporting_correction
            + strict_correction
            + ood_correction
            + coverage_correction
            - explicit_count_penalty
            - contradiction_penalty
            - ood_focus_penalty
        )
        final_score = max(0.0, min(1.0, blended_score))
        final_score = self._apply_focal_floor(
            final_score=final_score,
            entries=entries,
            focal_target_score=focal_target_score,
            core_target_score=core_target_score,
            disambiguation_target_score=disambiguation_target_score,
        )
        final_score = self._apply_decisive_caps(final_score=final_score, entries=entries)
        final_score = self._apply_disambiguation_caps(
            final_score=final_score,
            entries=entries,
            core_target_score=core_target_score,
            disambiguation_target_score=disambiguation_target_score,
        )
        final_score = self._apply_prompt_grounded_floor(
            final_score=final_score,
            stage1_review=stage1_review,
            entries=entries,
        )
        aggregate_profile = self._build_aggregate_profile(entries=entries)
        final_score = self._apply_extreme_calibration(
            final_score=final_score,
            stage1_review=stage1_review,
            entries=entries,
            aggregate_profile=aggregate_profile,
            core_target_score=core_target_score,
            disambiguation_target_score=disambiguation_target_score,
        )
        aggregate_suggested_rating = self._aggregate_suggested_rating(
            final_score=final_score,
            aggregate_profile=aggregate_profile,
        )

        if final_score >= 0.70:
            final_label = "pass"
        elif final_score <= 0.38:
            final_label = "fail"
        else:
            final_label = "partial"

        return {
            "overall_score": round(overall_score, 4),
            "strict_target_score": round(strict_target_score, 4),
            "focal_target_score": round(focal_target_score, 4),
            "supporting_target_score": round(supporting_target_score, 4),
            "core_target_score": round(core_target_score, 4),
            "disambiguation_target_score": round(disambiguation_target_score, 4),
            "ood_target_score": round(ood_target_score, 4),
            "coverage": round(coverage, 4),
            "decisive_clause_score": round(decisive_clause_score, 4) if decisive_clause_score is not None else None,
            "focal_correction": round(focal_correction, 4),
            "supporting_correction": round(supporting_correction, 4),
            "strict_correction": round(strict_correction, 4),
            "ood_correction": round(ood_correction, 4),
            "coverage_correction": round(coverage_correction, 4),
            "explicit_count_score": round(explicit_count_score, 4) if explicit_count_score is not None else None,
            "ood_focus_score": round(ood_focus_score, 4) if ood_focus_score is not None else None,
            "explicit_count_penalty": round(explicit_count_penalty, 4),
            "contradiction_penalty": round(contradiction_penalty, 4),
            "ood_focus_penalty": round(ood_focus_penalty, 4),
            "aggregation_weights": weights,
            "aggregate_suggested_rating": aggregate_suggested_rating,
            "aggregate_suggested_label": RATING_TO_LEGACY_LABEL.get(aggregate_suggested_rating),
            **aggregate_profile,
            "final_score": round(final_score, 4),
            "final_label": final_label,
            "selected_target_count": len(selected_targets),
        }

    def _coerce_direct_resolution(self, stage1_metadata: dict[str, object]) -> dict[str, object]:
        payload = stage1_metadata.get("direct_resolution")
        if not isinstance(payload, dict):
            return {
                "enabled": False,
                "suggested_rating": None,
                "suggested_label": "",
                "reason_code": "needs_stage2",
                "rationale": "",
                "blocked_by": [],
            }
        suggested_rating = normalize_rating(payload.get("suggested_rating"), allow_unjudgeable=False)
        if suggested_rating is None:
            suggested_rating = normalize_rating(payload.get("suggested_label"), allow_unjudgeable=False)
        return {
            "enabled": bool(payload.get("enabled")),
            "suggested_rating": suggested_rating,
            "suggested_label": RATING_TO_LEGACY_LABEL.get(suggested_rating, str(payload.get("suggested_label", "")).strip().upper()),
            "reason_code": str(payload.get("reason_code", "")).strip(),
            "rationale": str(payload.get("rationale", "")).strip(),
            "blocked_by": [
                str(item).strip()
                for item in payload.get("blocked_by", [])
                if str(item).strip()
            ][:8],
        }

    def _aggregate_direct_resolution(
        self,
        *,
        stage1_review: HolisticReview,
        direct_resolution: dict[str, object],
    ) -> dict:
        stage1_score = max(0.0, min(1.0, float(stage1_review.overall_alignment_score)))
        suggested_rating = normalize_rating(
            direct_resolution.get("suggested_rating", direct_resolution.get("suggested_label")),
            allow_unjudgeable=False,
        )
        if suggested_rating == 4:
            final_score = max(stage1_score, 0.88)
            final_label = "pass"
        elif suggested_rating == 1:
            final_score = min(0.22, stage1_score)
            final_label = "fail"
        else:
            final_score = min(0.79, max(0.55, stage1_score))
            final_label = "partial"
        return {
            "overall_score": round(stage1_score, 4),
            "strict_target_score": round(final_score, 4),
            "focal_target_score": round(final_score, 4),
            "supporting_target_score": round(final_score, 4),
            "core_target_score": round(final_score, 4),
            "disambiguation_target_score": round(final_score, 4),
            "ood_target_score": round(final_score, 4),
            "coverage": 1.0,
            "decisive_clause_score": None,
            "focal_correction": 0.0,
            "supporting_correction": 0.0,
            "strict_correction": 0.0,
            "ood_correction": 0.0,
            "coverage_correction": 0.0,
            "explicit_count_score": None,
            "ood_focus_score": None,
            "explicit_count_penalty": 0.0,
            "contradiction_penalty": 0.0,
            "ood_focus_penalty": 0.0,
            "aggregation_weights": {
                "overall": 1.0,
                "focal": 0.0,
                "supporting": 0.0,
                "strict": 0.0,
                "ood": 0.0,
                "coverage": 0.0,
            },
            "aggregate_suggested_rating": suggested_rating or 3,
            "aggregate_suggested_label": RATING_TO_LEGACY_LABEL.get(suggested_rating or 3),
            "decisive_core_contradiction_count": 0,
            "soft_unresolved_core_count": 0,
            "uncertainty_only_target_count": 0,
            "strong_nondecisive_contradiction_count": 0,
            "has_unresolved_decisive_core": False,
            "has_opposite_dominant_reading_signal": bool(suggested_rating == 1),
            "has_exact_count_issue": False,
            "has_background_only_issue": False,
            "final_score": round(final_score, 4),
            "final_label": final_label,
            "selected_target_count": 0,
            "direct_resolution_used": True,
            "direct_resolution": direct_resolution,
        }

    def _quality_adjusted_score(self, *, base_score: float, evidence_quality: str) -> float:
        factor = QUALITY_FACTORS.get(evidence_quality, 1.0)
        adjusted = 0.5 + ((base_score - 0.5) * factor)
        return max(0.0, min(1.0, adjusted))

    def _contradiction_penalty(self, *, entries: list[dict]) -> float:
        contradiction_penalty = 0.0
        for entry in entries:
            target = entry["target"]
            result = entry["result"]
            if result is None or result.final_status != "contradicted" or not target.strict_needed:
                continue
            factor = {"critical": 0.2, "high": 0.18, "medium": 0.16, "low": 0.1}.get(target.priority, 0.14)
            penalty = factor * max(0.0, min(1.0, float(result.confidence)))
            if self._is_core_target(target):
                penalty *= 1.0
            elif self._is_disambiguation_target(target):
                penalty *= 0.28
            else:
                penalty *= 0.18
            if not self._is_focal_target(target):
                penalty *= 0.55
            if target.target_type == "supporting_detail" and not target.mandatory_reasons:
                penalty *= 0.4
            if result.evidence_quality == "full_image_only":
                penalty *= 0.6
            contradiction_penalty += penalty
        return contradiction_penalty

    def _apply_decisive_caps(self, *, final_score: float, entries: list[dict]) -> float:
        decisive_entries = [
            entry
            for entry in entries
            if self._is_decisive_target(entry["target"]) and entry["result"] is not None
        ]
        if not decisive_entries:
            return final_score
        if any(
            entry["result"].final_status == "contradicted"
            and self._is_core_target(entry["target"])
            and self._is_focal_target(entry["target"])
            and entry["result"].evidence_quality != "full_image_only"
            and float(entry["result"].confidence) >= 0.75
            for entry in decisive_entries
        ):
            return min(final_score, 0.54)
        if any(
            entry["result"].final_status == "contradicted"
            and self._is_core_target(entry["target"])
            and self._is_focal_target(entry["target"])
            for entry in decisive_entries
        ):
            return min(final_score, 0.62)
        if any(
            entry["result"].final_status == "contradicted"
            and self._is_disambiguation_target(entry["target"])
            and self._is_focal_target(entry["target"])
            and float(entry["result"].confidence) >= 0.75
            for entry in decisive_entries
        ):
            return min(final_score, 0.69)
        if any(
            entry["result"].final_status == "uncertain"
            and self._is_core_target(entry["target"])
            and self._is_focal_target(entry["target"])
            for entry in decisive_entries
        ):
            return min(final_score, 0.78)
        return final_score

    def _apply_focal_floor(
        self,
        *,
        final_score: float,
        entries: list[dict],
        focal_target_score: float,
        core_target_score: float,
        disambiguation_target_score: float,
    ) -> float:
        focal_entries = [entry for entry in entries if self._is_focal_target(entry["target"]) and entry["result"] is not None]
        if not focal_entries:
            return final_score
        strong_focal_support = focal_target_score >= 0.72
        strong_core_support = core_target_score >= 0.72
        strong_disambiguation_support = disambiguation_target_score >= 0.68
        has_strong_focal_contradiction = any(
            entry["result"].final_status == "contradicted" and float(entry["result"].confidence) >= 0.72
            for entry in focal_entries
        )
        has_core_or_disambiguation_contradiction = any(
            entry["result"].final_status == "contradicted"
            and float(entry["result"].confidence) >= 0.72
            and (self._is_core_target(entry["target"]) or self._is_disambiguation_target(entry["target"]))
            for entry in focal_entries
        )
        if strong_focal_support and not has_strong_focal_contradiction:
            return max(final_score, 0.57)
        if strong_core_support and strong_disambiguation_support and not has_core_or_disambiguation_contradiction:
            return max(final_score, 0.62)
        return final_score

    def _apply_disambiguation_caps(
        self,
        *,
        final_score: float,
        entries: list[dict],
        core_target_score: float,
        disambiguation_target_score: float,
    ) -> float:
        focal_decisive_entries = [
            entry for entry in entries
            if entry["result"] is not None
            and self._is_focal_target(entry["target"])
            and entry["target"].target_type != "supporting_detail"
            and (self._is_core_target(entry["target"]) or self._is_disambiguation_target(entry["target"]))
        ]
        if not focal_decisive_entries:
            return final_score
        has_strong_disambiguation_contradiction = any(
            self._is_disambiguation_target(entry["target"])
            and entry["result"].final_status == "contradicted"
            and float(entry["result"].confidence) >= 0.72
            for entry in focal_decisive_entries
        )
        has_unresolved_disambiguation = any(
            self._is_disambiguation_target(entry["target"])
            and entry["result"].final_status in {"uncertain", "partially_supported"}
            for entry in focal_decisive_entries
        )
        if has_strong_disambiguation_contradiction and core_target_score < 0.62:
            return min(final_score, 0.72)
        if has_unresolved_disambiguation and core_target_score < 0.6:
            return min(final_score, 0.79)
        return final_score

    def _apply_prompt_grounded_floor(
        self,
        *,
        final_score: float,
        stage1_review: HolisticReview,
        entries: list[dict],
    ) -> float:
        if stage1_review.overall_alignment_score < 0.7:
            return final_score
        if self._has_high_confidence_core_contradiction(entries):
            return final_score
        return max(final_score, 0.44)

    def _apply_extreme_calibration(
        self,
        *,
        final_score: float,
        stage1_review: HolisticReview,
        entries: list[dict],
        aggregate_profile: dict[str, object],
        core_target_score: float,
        disambiguation_target_score: float,
    ) -> float:
        decisive_core_contradiction_count = int(aggregate_profile.get("decisive_core_contradiction_count", 0) or 0)
        strong_nondecisive_contradiction_count = int(
            aggregate_profile.get("strong_nondecisive_contradiction_count", 0) or 0
        )
        soft_unresolved_core_count = int(aggregate_profile.get("soft_unresolved_core_count", 0) or 0)
        has_unresolved_decisive_core = bool(aggregate_profile.get("has_unresolved_decisive_core"))
        if (
            stage1_review.overall_alignment_score >= 0.9
            and decisive_core_contradiction_count == 0
            and not has_unresolved_decisive_core
            and strong_nondecisive_contradiction_count < 2
            and soft_unresolved_core_count <= 1
            and core_target_score >= 0.66
            and disambiguation_target_score >= 0.58
            and not self._has_high_confidence_core_contradiction(entries)
        ):
            final_score = max(final_score, 0.84)
        if (
            str(stage1_review.overall_alignment_label).strip().lower() == "fail"
            and (
                decisive_core_contradiction_count >= 1
                or bool(aggregate_profile.get("has_opposite_dominant_reading_signal"))
            )
        ):
            final_score = min(final_score, 0.26)
        return final_score

    def _weighted_average(self, pairs: list[tuple[float, float]], *, default: float) -> float:
        if not pairs:
            return default
        denom = sum(weight for weight, _ in pairs)
        if denom <= 0:
            return default
        return sum(weight * value for weight, value in pairs) / denom

    def _focus_average(self, values: list[float]) -> float | None:
        if not values:
            return None
        return sum(values) / len(values)

    def _mandatory_focus_keys(self, target: VerificationTarget) -> list[str]:
        reasons = set(target.mandatory_reasons)
        focus_keys: list[str] = []
        if "explicit_count" in reasons and target.target_type == "exact_count" and self._is_core_target(target):
            focus_keys.append("explicit_count")
        if (
            "ood_antifact" in reasons
            and target.target_type in {"counterfactual_focal", "key_relation"}
            and self._is_core_target(target)
        ):
            focus_keys.append("ood_antifact")
        if focus_keys:
            return focus_keys
        if "explicit_count" in reasons and not target.coverage_unit_ids and self._is_core_target(target):
            focus_keys.append("explicit_count")
        if "ood_antifact" in reasons and not target.coverage_unit_ids and self._is_core_target(target):
            focus_keys.append("ood_antifact")
        return focus_keys

    def _is_focal_target(self, target: VerificationTarget) -> bool:
        return target.focality == "focal"

    def _is_core_target(self, target: VerificationTarget) -> bool:
        return str(getattr(target, "evidence_role", "")).strip().lower() == "core"

    def _is_disambiguation_target(self, target: VerificationTarget) -> bool:
        return str(getattr(target, "evidence_role", "")).strip().lower() == "disambiguation"

    def _is_decisive_target(self, target: VerificationTarget) -> bool:
        if not self._is_focal_target(target):
            return False
        if target.target_type in {"exact_count", "key_relation", "counterfactual_focal"}:
            return True
        if target.target_type == "supporting_detail":
            return False
        return bool(self._is_core_target(target) and target.strict_needed)

    def _has_high_confidence_core_contradiction(self, entries: list[dict]) -> bool:
        return any(
            entry["result"] is not None
            and entry["result"].final_status == "contradicted"
            and float(entry["result"].confidence) >= 0.72
            and self._is_core_target(entry["target"])
            and self._is_focal_target(entry["target"])
            for entry in entries
        )

    def _build_aggregate_profile(self, *, entries: list[dict]) -> dict[str, object]:
        decisive_core_contradiction_count = 0
        soft_unresolved_core_count = 0
        uncertainty_only_target_count = 0
        strong_nondecisive_contradiction_count = 0
        has_unresolved_decisive_core = False
        has_exact_count_issue = False
        issue_targets: list[VerificationTarget] = []
        for entry in entries:
            target = entry["target"]
            result = entry["result"]
            if result is None or not self._is_focal_target(target) or not self._is_core_target(target):
                continue
            status = str(result.final_status).strip().lower()
            confidence = float(result.confidence)
            decisive = self._is_decisive_target(target)
            broad_semantic = self._looks_broad_semantic_target(target)
            if target.target_type == "exact_count" and status != "supported":
                has_exact_count_issue = True
            if status == "contradicted" and decisive and confidence >= 0.72:
                decisive_core_contradiction_count += 1
                issue_targets.append(target)
                continue
            if decisive and status in {"uncertain", "partially_supported"}:
                has_unresolved_decisive_core = True
                if target.target_type == "exact_count":
                    has_exact_count_issue = True
                issue_targets.append(target)
                continue
            if status in {"uncertain", "partially_supported"} and not decisive:
                uncertainty_only_target_count += 1
                if broad_semantic:
                    soft_unresolved_core_count += 1
                issue_targets.append(target)
                continue
            if status == "contradicted" and not decisive and confidence >= 0.72:
                strong_nondecisive_contradiction_count += 1
                issue_targets.append(target)
        has_background_only_issue = bool(issue_targets) and all(target.target_type == "global_composition" for target in issue_targets)
        has_opposite_dominant_reading_signal = decisive_core_contradiction_count >= 1 and not has_background_only_issue
        return {
            "decisive_core_contradiction_count": decisive_core_contradiction_count,
            "soft_unresolved_core_count": soft_unresolved_core_count,
            "uncertainty_only_target_count": uncertainty_only_target_count,
            "strong_nondecisive_contradiction_count": strong_nondecisive_contradiction_count,
            "has_unresolved_decisive_core": has_unresolved_decisive_core,
            "has_opposite_dominant_reading_signal": has_opposite_dominant_reading_signal,
            "has_exact_count_issue": has_exact_count_issue,
            "has_background_only_issue": has_background_only_issue,
        }

    def _aggregate_suggested_rating(self, *, final_score: float, aggregate_profile: dict[str, object]) -> int:
        if bool(aggregate_profile.get("has_opposite_dominant_reading_signal")):
            return 1
        if int(aggregate_profile.get("decisive_core_contradiction_count", 0) or 0) >= 1:
            return 1
        if final_score < 0.30:
            return 1
        if bool(aggregate_profile.get("has_unresolved_decisive_core")):
            return 3 if final_score >= 0.62 else 2
        if (
            final_score >= 0.84
            and int(aggregate_profile.get("strong_nondecisive_contradiction_count", 0) or 0) < 2
            and int(aggregate_profile.get("soft_unresolved_core_count", 0) or 0) <= 1
        ):
            return 4
        if final_score >= 0.62:
            return 3
        if final_score >= 0.30:
            return 2
        return 1

    def _looks_broad_semantic_target(self, target: VerificationTarget) -> bool:
        lowered = str(getattr(target, "summary", "") or "").strip().lower()
        if not lowered:
            return False
        return any(
            pattern in lowered
            for pattern in (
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
        )
