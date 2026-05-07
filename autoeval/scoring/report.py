from __future__ import annotations

from autoeval.common.json_utils import to_jsonable
from autoeval.stage1.schemas import HolisticReview, TargetVerificationResult, VerificationTarget


class ReportBuilder:
    def build(
        self,
        *,
        metadata: dict,
        stage1_review: HolisticReview,
        selected_targets: list[VerificationTarget],
        skipped_targets: list[VerificationTarget],
        target_results: list[TargetVerificationResult],
        scores: dict,
        textual_adjudication: dict | None = None,
    ) -> dict:
        report = {
            "metadata": metadata,
            "stage1_review": to_jsonable(stage1_review),
            "selected_targets": to_jsonable(selected_targets),
            "skipped_targets": to_jsonable(skipped_targets),
            "stage2_target_results": to_jsonable(target_results),
            "scores": scores,
            "aggregate_rating": scores.get("aggregate_suggested_rating"),
            "aggregate_label": scores.get("aggregate_suggested_label"),
            "final_score": scores["final_score"],
            "summary_verdict": scores["final_label"],
        }
        if textual_adjudication is not None:
            report["textual_adjudication"] = textual_adjudication
        return report
