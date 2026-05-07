from __future__ import annotations

import json
import sys
from typing import Any


def _shorten(text: Any, limit: int = 180) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return f"{value[: limit - 3]}..."


class VerboseConsole:
    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def emit(self, message: str) -> None:
        if not self.enabled:
            return
        print(message, file=sys.stderr, flush=True)

    def case_start(self, *, case_label: str, scene_graph_path: str, image_ref: str) -> None:
        self.emit(f"[case {case_label}] start scene_graph={scene_graph_path} image={image_ref}")

    def stage1_review(self, review: Any) -> None:
        self.emit(
            "[stage1] overall="
            f"{getattr(review, 'overall_alignment_label', 'unknown')} "
            f"score={float(getattr(review, 'overall_alignment_score', 0.0)):.3f} "
            f"rationale={_shorten(getattr(review, 'overall_rationale', ''))}"
        )
        suspicious = list(getattr(review, "suspicious_areas", []) or [])
        uncertain = list(getattr(review, "uncertain_areas", []) or [])
        if suspicious:
            self.emit(f"[stage1] suspicious={json.dumps(suspicious[:4], ensure_ascii=True)}")
        if uncertain:
            self.emit(f"[stage1] uncertain={json.dumps(uncertain[:4], ensure_ascii=True)}")

    def stage1_targets(self, *, selected_targets: list[Any], skipped_targets: list[Any]) -> None:
        self.emit(f"[stage1] selected_targets={len(selected_targets)} skipped_targets={len(skipped_targets)}")
        for index, target in enumerate(selected_targets, start=1):
            self.emit(
                f"[stage1][target {index}] id={getattr(target, 'target_id', '')} "
                f"type={getattr(target, 'target_type', '')} "
                f"priority={getattr(target, 'priority', '')} "
                f"strict={getattr(target, 'strict_needed', False)} "
                f"summary={_shorten(getattr(target, 'summary', ''))}"
            )

    def target_start(self, *, target: Any) -> None:
        self.emit(
            f"[stage2][{getattr(target, 'target_id', '')}] start "
            f"type={getattr(target, 'target_type', '')} "
            f"priority={getattr(target, 'priority', '')} "
            f"summary={_shorten(getattr(target, 'summary', ''))}"
        )

    def planner_decision(
        self,
        *,
        target_id: str,
        turn_index: int,
        decision: Any,
        remaining_budgets: dict[str, int],
        budget_exhausted: bool,
    ) -> None:
        arguments = getattr(decision, "arguments", {}) or {}
        self.emit(
            f"[stage2][{target_id}][planner turn={turn_index}] "
            f"action={getattr(decision, 'action_type', '')} "
            f"intent={getattr(decision, 'action_intent', '') or '-'} "
            f"expert={getattr(decision, 'expert_name', '') or '-'} "
            f"args={json.dumps(arguments, ensure_ascii=True)} "
            f"budget_exhausted={budget_exhausted} "
            f"remaining={json.dumps(remaining_budgets, ensure_ascii=True)}"
        )
        justification = _shorten(getattr(decision, "justification", ""))
        if justification:
            self.emit(f"[stage2][{target_id}][planner] why={justification}")

    def expert_result(self, *, target_id: str, trace: Any) -> None:
        response = getattr(trace, "response", {}) or {}
        regions = response.get("regions") or []
        region_bits = []
        for item in regions[:3]:
            region_id = item.get("region_id", "?")
            bbox = item.get("bbox")
            region_bits.append(f"{region_id}:{bbox}")
        region_summary = f" regions=[{', '.join(region_bits)}]" if region_bits else ""
        self.emit(
            f"[stage2][{target_id}][{getattr(trace, 'expert_name', '')}] "
            f"status={getattr(trace, 'status', '')} "
            f"verdict={response.get('verdict', '-') } "
            f"confidence={response.get('confidence', '-') } "
            f"summary={_shorten(response.get('summary', ''))}{region_summary}"
        )

    def target_end(self, *, target_id: str, final_status: str, confidence: float, rationale: str) -> None:
        self.emit(
            f"[stage2][{target_id}] final_status={final_status} "
            f"confidence={confidence:.3f} rationale={_shorten(rationale)}"
        )

    def case_end(self, *, case_label: str, final_score: float, verdict: str) -> None:
        self.emit(f"[case {case_label}] done final_score={final_score:.4f} verdict={verdict}")

    def benchmark_case_start(self, *, index: int, total: int, testcase_id: str, row_id: int, image_path: str) -> None:
        self.emit(f"[benchmark] case {index}/{total} testcase_id={testcase_id} row_id={row_id} image={image_path}")

    def benchmark_case_end(self, *, testcase_id: str, row_id: int, pred_score: int, gt_score: int | None, final_score: float, verdict: str) -> None:
        self.emit(
            f"[benchmark] done testcase_id={testcase_id} row_id={row_id} "
            f"pred={pred_score} gt={gt_score} final_score={final_score:.4f} verdict={verdict}"
        )
