from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
import math
import multiprocessing as mp
from pathlib import Path
import queue
import sys
import time
from typing import Any
import json

from autoeval.common.json_utils import read_json, write_json
from autoeval.common.ratings import (
    PREDICTABLE_LEGACY_LABELS,
    PREDICTABLE_RATINGS,
    RATING_TO_LEGACY_LABEL,
    legacy_label_to_rating,
    normalize_legacy_label,
    normalize_rating,
)
from autoeval.common.verbose import VerboseConsole
from autoeval.data.benchmark_loader import BenchmarkRow, load_aligned_benchmark_rows, load_jsonl_rows
from autoeval.experts.registry import VisualExpertRuntimeConfig
from autoeval.llm.gpt_client import GPTClientConfig, RepoGPTClient
from autoeval.main.pipeline import HolisticTargetEvaluationPipeline, PipelineConfig
from autoeval.scoring.textual_adjudicator import TEXTUAL_ADJUDICATION_SCHEMA_VERSION
from autoeval.stage2.target_controller import ControllerBudgets
from prompts.aggregate.textual_human_prompt_variants import (
    DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT,
    normalize_textual_human_prompt_variant,
)
from prompts.stage1.target_proposal import (
    DEFAULT_STAGE1_TARGET_PROPOSAL_PROMPT_VARIANT,
    normalize_stage1_target_proposal_prompt_variant,
)
from prompts.stage2.planner import (
    DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT,
    normalize_stage2_planner_prompt_variant,
)
from prompts.counterfactual_graph_instruction import SCENE_GRAPH_PROMPT


@dataclass
class BenchmarkRuntimeConfig:
    max_row_seconds: int = 1800
    kill_grace_seconds: int = 5
    gpu_ids: tuple[int, ...] = ()
    workers_per_gpu: int = 1


@dataclass
class _WorkerSlot:
    worker_id: int
    process: Any
    task_queue: Any
    assigned_gpu_id: int | None = None
    ready: bool = False
    current_index: int | None = None
    current_row: BenchmarkRow | None = None
    started_at: float = 0.0


@dataclass
class _Stage2TargetJob:
    index: int
    row: BenchmarkRow
    scene_graph_path: str
    target_id: str
    target_order: int


@dataclass
class _SceneGraphCase:
    index: int
    testcase_id: str
    caption: str
    source_row_id: int
    caption_mismatch: str = ""


@dataclass
class BenchmarkRunConfig:
    jsonl_path: str
    scene_graph_dir: str
    output_dir: str
    annotations_jsonl: str | None = None
    expert_config_path: str = ""
    limit_cases: int | None = None
    max_rows: int | None = None
    score_threshold: float = 0.55
    max_targets: int = 6
    main_model_version: str = "gpt5.4"
    planner_model_version: str = "gpt5.4"
    expert_fallback_model_version: str = "gpt5.2"
    adjudication_model_version: str | None = None
    enable_textual_adjudication: bool = False
    textual_human_prompt_variant: str = DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT
    stage1_target_prompt_variant: str = DEFAULT_STAGE1_TARGET_PROPOSAL_PROMPT_VARIANT
    stage2_planner_prompt_variant: str = DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT
    credential_name: str = "default"
    verbose: bool = False
    show_progress: bool = True
    resume: bool = False
    max_workers: int = 1
    controller_budgets: ControllerBudgets = field(default_factory=ControllerBudgets)
    visual_expert_runtime: VisualExpertRuntimeConfig = field(default_factory=VisualExpertRuntimeConfig)
    benchmark_runtime: BenchmarkRuntimeConfig = field(default_factory=BenchmarkRuntimeConfig)
    stage: str = "all"


class BenchmarkProgressTracker:
    def __init__(self, *, total: int, enabled: bool = True, show_accuracy: bool = True) -> None:
        self.total = max(int(total), 0)
        self.enabled = bool(enabled) and self.total > 0
        self.show_accuracy = bool(show_accuracy)
        self.stream = sys.stderr
        self._use_live_bar = self.enabled and hasattr(self.stream, "isatty") and bool(self.stream.isatty())
        self.started_at = time.monotonic()
        self.completed = 0
        self.correct = 0
        self.scored_total = 0
        self.errors = 0
        self.resumed = 0
        self.last_case_label = "-"
        self._last_render_length = 0
        self._last_log_completed = -1
        self._last_log_time = 0.0

    def start(self) -> None:
        if not self.enabled:
            return
        self._render(force=True)

    def update(self, *, record: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.completed += 1
        counted, correct = _progress_metric_outcome(record)
        self.scored_total += int(counted)
        self.correct += int(correct)
        self.errors += int(bool(record.get("is_error")))
        self.resumed += int(bool(record.get("resume_reused")))
        progress_label = str(record.get("progress_label") or "").strip()
        if progress_label:
            self.last_case_label = progress_label
        else:
            testcase_id = str(record.get("testcase_id") or "-")
            row_id = record.get("row_id")
            self.last_case_label = f"{testcase_id}__{row_id}" if row_id is not None else testcase_id
        self._render(force=self.completed >= self.total)

    def close(self) -> None:
        if not self.enabled:
            return
        self._render(force=True)
        if self._use_live_bar:
            print(file=self.stream, flush=True)

    def log_event(self, message: str) -> None:
        text = str(message).strip()
        if not text:
            return
        if self._use_live_bar:
            print(file=self.stream, flush=True)
        print(text, file=self.stream, flush=True)
        if self.enabled and self._use_live_bar and self.completed < self.total:
            self._render(force=True)

    def _render(self, *, force: bool) -> None:
        if not self.enabled:
            return
        now = time.monotonic()
        if not force and not self._should_render(now=now):
            return
        line = self._build_line(now=now)
        if self._use_live_bar:
            padded = line
            if len(padded) < self._last_render_length:
                padded = padded + (" " * (self._last_render_length - len(padded)))
            print(f"\r{padded}", end="", file=self.stream, flush=True)
            self._last_render_length = len(padded)
        else:
            print(line, file=self.stream, flush=True)
        self._last_log_completed = self.completed
        self._last_log_time = now

    def _should_render(self, *, now: float) -> bool:
        if self._use_live_bar:
            return True
        if self.completed in {0, self.total}:
            return True
        if self.completed - self._last_log_completed >= 5:
            return True
        return (now - self._last_log_time) >= 30.0

    def _build_line(self, *, now: float) -> str:
        ratio = (self.completed / self.total) if self.total else 0.0
        percent = ratio * 100.0
        elapsed = max(now - self.started_at, 0.0)
        rate = (elapsed / self.completed) if self.completed else 0.0
        remaining = max(self.total - self.completed, 0)
        eta = rate * remaining
        accuracy = (self.correct / self.scored_total) if self.scored_total else 0.0
        live = max(self.completed - self.resumed, 0)
        accuracy_text = f" acc={accuracy:.3f}" if self.show_accuracy else ""
        if self._use_live_bar:
            bar_width = 24
            filled = min(bar_width, int(round(bar_width * ratio)))
            bar = "#" * filled + "-" * (bar_width - filled)
            return (
                f"[benchmark] [{bar}] {self.completed}/{self.total} "
                f"{percent:5.1f}%{accuracy_text} err={self.errors} "
                f"resume={self.resumed} live={live} "
                f"elapsed={self._format_seconds(elapsed)} eta={self._format_seconds(eta)} "
                f"last={self.last_case_label}"
            )
        return (
            f"[benchmark] progress {self.completed}/{self.total} "
            f"({percent:.1f}%){accuracy_text} err={self.errors} "
            f"resume={self.resumed} live={live} "
            f"elapsed={self._format_seconds(elapsed)} eta={self._format_seconds(eta)} "
            f"last={self.last_case_label}"
        )

    @staticmethod
    def _format_seconds(value: float) -> str:
        total_seconds = max(int(round(value)), 0)
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def predicted_score_from_report(report: dict[str, Any], threshold: float) -> int:
    final_score = float(report["final_score"])
    verdict = str(report.get("summary_verdict", "partial"))
    if verdict == "pass":
        return 1
    if verdict == "fail":
        return 0
    return 1 if final_score >= threshold else 0


ORDINAL_LABEL_TO_SCORE = {
    **{label: rating for rating, label in RATING_TO_LEGACY_LABEL.items()},
}
PREDICTABLE_ORDINAL_LABELS = set(PREDICTABLE_LEGACY_LABELS)
ORDINAL_EVALUATION_MODE = "ordinal_textual_adjudication"
BINARY_EVALUATION_MODE = "binary_thresholded"
SCENE_GRAPH_MAX_OUTPUT_TOKENS = 10000


def _normalize_ordinal_label(value: Any, *, explicit_rating: bool = False) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not value.is_integer():
            return None
        numeric = int(value)
        if numeric == 1 and not explicit_rating:
            return None
        if numeric in {1, 2, 3, 4}:
            return RATING_TO_LEGACY_LABEL.get(numeric)
        return None
    return normalize_legacy_label(value)


def _normalize_ordinal_rating(value: Any, *, explicit_rating: bool = False) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not value.is_integer():
            return None
        numeric = int(value)
        if numeric == 1 and not explicit_rating:
            return None
        if numeric in {1, 2, 3, 4}:
            return numeric
        return None
    return normalize_rating(value)


def _ground_truth_ordinal_fields(*, gt_score: Any) -> dict[str, Any]:
    gt_label = _normalize_ordinal_label(gt_score, explicit_rating=False)
    gt_rating = _normalize_ordinal_rating(gt_score, explicit_rating=False)
    return {
        "gt_rating": gt_rating,
        "gt_label": gt_label,
        "gt_ordinal_score": gt_rating,
    }


def _prediction_ordinal_fields_for_record(
    *,
    gt_score: Any,
    textual_label: Any,
    is_error: bool,
    variant: str,
) -> dict[str, Any]:
    gt_label = _normalize_ordinal_label(gt_score, explicit_rating=False)
    raw_pred_rating = _normalize_ordinal_rating(textual_label, explicit_rating=True)
    pred_rating = raw_pred_rating if raw_pred_rating in PREDICTABLE_RATINGS else None
    pred_label = RATING_TO_LEGACY_LABEL.get(pred_rating)
    if gt_label is None:
        reason = "invalid_gt_label"
    elif gt_label == "UNJUDGEABLE":
        reason = "unjudgeable_gt"
    elif is_error:
        reason = "error"
    elif pred_label is None:
        reason = "missing_prediction"
    else:
        reason = "none"
    return {
        f"pred_{variant}_rating": pred_rating,
        f"pred_{variant}_label": pred_label,
        f"pred_{variant}_ordinal_score": pred_rating,
        f"{variant}_ordinal_excluded_reason": reason,
    }


def _ordinal_view(record: dict[str, Any], *, variant: str = "human") -> dict[str, Any]:
    gt_label = _normalize_ordinal_label(record.get("gt_label"), explicit_rating=True)
    if gt_label is None:
        gt_label = _normalize_ordinal_label(record.get("gt_score"), explicit_rating=False)
    gt_rating = _normalize_ordinal_rating(record.get("gt_rating"), explicit_rating=True)
    if gt_rating is None:
        gt_rating = _normalize_ordinal_rating(record.get("gt_ordinal_score"), explicit_rating=True)
    if gt_rating is None:
        gt_rating = _normalize_ordinal_rating(gt_label, explicit_rating=True)
    pred_rating = _normalize_ordinal_rating(record.get(f"pred_{variant}_rating"), explicit_rating=True)
    pred_label = _normalize_ordinal_label(record.get(f"pred_{variant}_label"), explicit_rating=True)
    if pred_label is None:
        pred_label = _normalize_ordinal_label(record.get(f"textual_adjudication_{variant}_label"), explicit_rating=True)
    if pred_rating is None and variant in {"strict", "human"}:
        pred_rating = _normalize_ordinal_rating(record.get(f"textual_adjudication_{variant}_rating"), explicit_rating=True)
    if pred_rating is None and variant == "aggregate":
        pred_rating = _normalize_ordinal_rating(record.get("pred_aggregate_rating"), explicit_rating=True)
    if pred_rating is None and pred_label is not None:
        pred_rating = legacy_label_to_rating(pred_label)
    if pred_rating not in PREDICTABLE_RATINGS:
        pred_rating = None
        pred_label = None
    elif pred_label is None:
        pred_label = RATING_TO_LEGACY_LABEL.get(pred_rating)
    gt_ordinal_score = record.get("gt_ordinal_score")
    if not isinstance(gt_ordinal_score, int):
        gt_ordinal_score = gt_rating
    pred_ordinal_score = record.get(f"pred_{variant}_ordinal_score")
    if not isinstance(pred_ordinal_score, int):
        pred_ordinal_score = pred_rating
    reason = str(record.get(f"{variant}_ordinal_excluded_reason", "")).strip()
    if not reason:
        reason = str(
            _prediction_ordinal_fields_for_record(
                gt_score=record.get("gt_score"),
                textual_label=(
                    record.get(f"pred_{variant}_rating")
                    if variant == "aggregate"
                    else record.get(f"textual_adjudication_{variant}_rating", record.get(f"textual_adjudication_{variant}_label"))
                ),
                is_error=bool(record.get("is_error")),
                variant=variant,
            )[f"{variant}_ordinal_excluded_reason"]
        )
    return {
        "gt_rating": gt_rating,
        "gt_label": gt_label,
        "pred_rating": pred_rating,
        "pred_label": pred_label,
        "gt_ordinal_score": gt_ordinal_score,
        "pred_ordinal_score": pred_ordinal_score,
        "ordinal_excluded_reason": reason,
        "is_error": bool(record.get("is_error")),
    }


def _record_has_dual_ordinal_fields(record: dict[str, Any]) -> bool:
    required_legacy = (
        "gt_label",
        "gt_ordinal_score",
        "pred_strict_label",
        "pred_strict_ordinal_score",
        "strict_ordinal_excluded_reason",
        "pred_human_label",
        "pred_human_ordinal_score",
        "human_ordinal_excluded_reason",
        "textual_adjudication_strict_label",
        "textual_adjudication_human_label",
    )
    if not all(key in record for key in required_legacy):
        return False
    return True


def _is_ordinal_dataset(records: list[dict[str, Any]]) -> bool:
    return any(
        any(
            key in record and record.get(key) not in (None, "")
            for key in (
                "gt_rating",
                "gt_label",
                "pred_human_rating",
                "pred_strict_rating",
                "pred_aggregate_rating",
                "textual_adjudication_human_rating",
                "textual_adjudication_strict_rating",
            )
        )
        or _normalize_ordinal_label(record.get("gt_score"), explicit_rating=False) is not None
        or (
            _normalize_ordinal_rating(record.get("gt_score"), explicit_rating=False) is not None
            and _normalize_ordinal_rating(record.get("gt_score"), explicit_rating=False) != 1
        )
        for record in records
    )


def _safe_metric_float(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return numeric


def _compute_ordinal_correlations(expected: list[int], predicted: list[int]) -> tuple[float | None, float | None]:
    if len(expected) < 2 or len(predicted) < 2:
        return None, None
    from scipy import stats

    spearman_result = stats.spearmanr(expected, predicted)
    spearman_value = _safe_metric_float(getattr(spearman_result, "correlation", None))
    pearson_result = stats.pearsonr(expected, predicted)
    pearson_value = _safe_metric_float(getattr(pearson_result, "statistic", pearson_result[0]))
    return spearman_value, pearson_value


def _infer_annotations_path(jsonl_path: str | Path, annotations_jsonl: str | Path | None = None) -> Path | None:
    if annotations_jsonl is not None:
        explicit = Path(annotations_jsonl).resolve()
        return explicit if explicit.exists() else None
    parent = Path(jsonl_path).resolve().parent
    candidates = sorted(parent.glob("annotations*.jsonl"))
    if len(candidates) == 1:
        return candidates[0]
    preferred = parent / f"annotations_{parent.name}.jsonl"
    if preferred.exists():
        return preferred
    return candidates[0] if candidates else None


def _load_annotations_by_image(
    jsonl_path: str | Path,
    annotations_jsonl: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    path = _infer_annotations_path(jsonl_path, annotations_jsonl)
    if path is None or not path.exists():
        return {}
    annotations: dict[str, dict[str, Any]] = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            image_id = str(payload.get("metadata", {}).get("image_id", "")).strip()
            if image_id:
                annotations[image_id] = payload
    return annotations


def _annotation_for_row(row: BenchmarkRow, annotations_by_image: dict[str, dict[str, Any]] | None) -> dict[str, Any] | None:
    image_id = Path(str(row.image_path)).stem
    annotation = (annotations_by_image or {}).get(image_id)
    return annotation if isinstance(annotation, dict) else None


def _annotation_gt_score(row: BenchmarkRow, annotations_by_image: dict[str, dict[str, Any]] | None) -> Any:
    annotation = _annotation_for_row(row, annotations_by_image)
    if annotation is not None:
        translated_rating = annotation.get("rating")
        if translated_rating not in (None, ""):
            return translated_rating
        legacy_score = annotation.get("score")
        if legacy_score not in (None, ""):
            return legacy_score
    return row.score


def _record_matches_annotation_ground_truth(
    *,
    record: dict[str, Any],
    row: BenchmarkRow,
    annotations_by_image: dict[str, dict[str, Any]] | None,
) -> bool:
    expected_gt_score = _annotation_gt_score(row, annotations_by_image)
    if record.get("gt_score") != expected_gt_score:
        return False
    expected_gt_rating = _normalize_ordinal_rating(expected_gt_score, explicit_rating=False)
    record_gt_rating = _normalize_ordinal_rating(record.get("gt_rating"), explicit_rating=True)
    if record_gt_rating is None:
        record_gt_rating = _normalize_ordinal_rating(record.get("gt_ordinal_score"), explicit_rating=True)
    if record_gt_rating is None:
        record_gt_rating = _normalize_ordinal_rating(record.get("gt_label", record.get("gt_score")), explicit_rating=True)
    if expected_gt_rating is not None and record_gt_rating != expected_gt_rating:
        return False
    expected_gt_label = _normalize_ordinal_label(expected_gt_score, explicit_rating=False)
    record_gt_label = _normalize_ordinal_label(record.get("gt_label"), explicit_rating=True)
    if record_gt_label is None:
        record_gt_label = _normalize_ordinal_label(record.get("gt_score"), explicit_rating=False)
    if expected_gt_label is not None and record_gt_label != expected_gt_label:
        return False
    return True


def _progress_metric_outcome(record: dict[str, Any]) -> tuple[bool, bool]:
    ordinal_view = _ordinal_view(record)
    gt_label = ordinal_view["gt_label"]
    if gt_label is not None:
        if gt_label == "UNJUDGEABLE":
            return False, False
        return True, bool(ordinal_view["pred_label"] == gt_label)
    gt = record.get("gt_score")
    return gt is not None, bool(gt is not None and record.get("pred_score") == gt)


def _format_error_value(error: Exception) -> str:
    text = str(error)
    prefix = f"{type(error).__name__}: "
    if text.startswith(prefix):
        return text
    return f"{type(error).__name__}: {text}"


def _binary_summary_bucket() -> dict[str, Any]:
    return {
        "total": 0,
        "valid_total": 0,
        "error_total": 0,
        "correct": 0,
        "textual_adjudication_counts": {
            "EXACT": 0,
            "SLIGHT_DEVIATION": 0,
            "CLEAR_DEVIATION": 0,
            "MISSING_OR_OPPOSITE": 0,
        },
        "textual_adjudication_prompt_internal_stats": _empty_textual_issue_stats(),
        "textual_adjudication_prompt_external_stats": _empty_textual_issue_stats(),
    }


def _empty_prediction_counts() -> dict[str, int]:
    return {
        "EXACT": 0,
        "SLIGHT_DEVIATION": 0,
        "CLEAR_DEVIATION": 0,
        "MISSING_OR_OPPOSITE": 0,
    }


def _empty_ordinal_confusion() -> dict[str, dict[str, int]]:
    columns = [*sorted(PREDICTABLE_ORDINAL_LABELS, key=lambda item: ORDINAL_LABEL_TO_SCORE[item], reverse=True), "MISSING_PREDICTION"]
    return {
        row_label: {column: 0 for column in columns}
        for row_label in sorted(PREDICTABLE_ORDINAL_LABELS, key=lambda item: ORDINAL_LABEL_TO_SCORE[item], reverse=True)
    }


def _ordinal_summary_bucket() -> dict[str, Any]:
    return {
        "total": 0,
        "valid_total": 0,
        "error_total": 0,
        "correct": 0,
        "valid_correct": 0,
        "ordinal_total": 0,
        "ordinal_valid_total": 0,
        "ordinal_error_total": 0,
        "ordinal_unjudgeable_total": 0,
        "ordinal_missing_prediction_total": 0,
        "ordinal_gt_scores": [],
        "ordinal_pred_scores": [],
        "prediction_counts": _empty_prediction_counts(),
        "confusion": _empty_ordinal_confusion(),
        "textual_adjudication_prompt_internal_stats": _empty_textual_issue_stats(),
        "textual_adjudication_prompt_external_stats": _empty_textual_issue_stats(),
    }


def _empty_textual_issue_stats() -> dict[str, Any]:
    return {
        "rows_with_errors": 0,
        "item_total": 0,
        "target_counts": {},
        "severity_counts": {},
        "type_counts": {},
    }


def _normalize_textual_issue_items(payload: Any) -> list[dict[str, str]]:
    if not isinstance(payload, list):
        return []
    normalized: list[dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        target = str(item.get("target", "")).strip().upper()
        severity = str(item.get("severity", "")).strip().upper()
        error_type = str(item.get("type", "")).strip().upper()
        description = str(item.get("description", "")).strip()
        if not (target and severity and error_type and description):
            continue
        normalized.append(
            {
                "target": target,
                "severity": severity,
                "type": error_type,
                "description": description,
            }
        )
    return normalized


def _accumulate_textual_issue_stats(stats: dict[str, Any], payload: Any) -> None:
    issues = _normalize_textual_issue_items(payload)
    if not issues:
        return
    stats["rows_with_errors"] += 1
    stats["item_total"] += len(issues)
    target_counts = stats["target_counts"]
    severity_counts = stats["severity_counts"]
    type_counts = stats["type_counts"]
    for issue in issues:
        target = issue["target"]
        severity = issue["severity"]
        error_type = issue["type"]
        target_counts[target] = int(target_counts.get(target, 0)) + 1
        severity_counts[severity] = int(severity_counts.get(severity, 0)) + 1
        type_counts[error_type] = int(type_counts.get(error_type, 0)) + 1


def _summarize_binary(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    resumed_total = sum(int(bool(record.get("resume_reused"))) for record in records)
    valid_records = [record for record in records if not record.get("is_error")]
    valid_total = len(valid_records)
    error_total = total - valid_total
    correct = sum(int(record["pred_score"] == record["gt_score"]) for record in records if record["gt_score"] is not None)
    valid_correct = sum(
        int(record["pred_score"] == record["gt_score"])
        for record in valid_records
        if record["gt_score"] is not None
    )
    confusion = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    textual_adjudication_counts = {
        "EXACT": 0,
        "SLIGHT_DEVIATION": 0,
        "CLEAR_DEVIATION": 0,
        "MISSING_OR_OPPOSITE": 0,
    }
    prompt_internal_stats = _empty_textual_issue_stats()
    prompt_external_stats = _empty_textual_issue_stats()
    by_model: dict[str, dict[str, Any]] = {}
    for record in valid_records:
        gt = record["gt_score"]
        pred = record.get("pred_score")
        if gt is not None:
            if gt == 1 and pred == 1:
                confusion["tp"] += 1
            elif gt == 0 and pred == 0:
                confusion["tn"] += 1
            elif gt == 0 and pred == 1:
                confusion["fp"] += 1
            elif gt == 1 and pred == 0:
                confusion["fn"] += 1
        model = record.get("model") or "unknown"
        bucket = by_model.setdefault(model, _binary_summary_bucket())
        bucket["valid_total"] += 1
        bucket["correct"] += int(gt is not None and gt == pred)
        label = str(record.get("textual_adjudication_human_label", "")).strip().upper()
        if label in textual_adjudication_counts:
            textual_adjudication_counts[label] += 1
            bucket["textual_adjudication_counts"][label] += 1
        _accumulate_textual_issue_stats(
            prompt_internal_stats,
            record.get("textual_adjudication_human_prompt_internal_errors"),
        )
        _accumulate_textual_issue_stats(
            prompt_external_stats,
            record.get("textual_adjudication_human_prompt_external_errors"),
        )
        _accumulate_textual_issue_stats(
            bucket["textual_adjudication_prompt_internal_stats"],
            record.get("textual_adjudication_human_prompt_internal_errors"),
        )
        _accumulate_textual_issue_stats(
            bucket["textual_adjudication_prompt_external_stats"],
            record.get("textual_adjudication_human_prompt_external_errors"),
        )
    for record in records:
        model = record.get("model") or "unknown"
        bucket = by_model.setdefault(model, _binary_summary_bucket())
        bucket["total"] += 1
        bucket["error_total"] += int(bool(record.get("is_error")))
    return {
        "evaluation_mode": BINARY_EVALUATION_MODE,
        "total": total,
        "resumed_total": resumed_total,
        "live_total": total - resumed_total,
        "valid_total": valid_total,
        "error_total": error_total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "valid_correct": valid_correct,
        "accuracy_excluding_errors": valid_correct / valid_total if valid_total else 0.0,
        "confusion": confusion,
        "textual_adjudication_counts": textual_adjudication_counts,
        "textual_adjudication_prompt_internal_stats": prompt_internal_stats,
        "textual_adjudication_prompt_external_stats": prompt_external_stats,
        "by_model": {
            model: {
                **bucket,
                "accuracy": bucket["correct"] / bucket["total"] if bucket["total"] else 0.0,
                "accuracy_excluding_errors": (
                    bucket["correct"] / bucket["valid_total"] if bucket["valid_total"] else 0.0
                ),
            }
            for model, bucket in sorted(by_model.items())
        },
    }


def _summarize_ordinal_variant(records: list[dict[str, Any]], *, variant: str) -> dict[str, Any]:
    total = len(records)
    resumed_total = sum(int(bool(record.get("resume_reused"))) for record in records)
    valid_records = [record for record in records if not record.get("is_error")]
    valid_total = len(valid_records)
    error_total = total - valid_total
    prediction_counts = _empty_prediction_counts()
    confusion = _empty_ordinal_confusion()
    prompt_internal_stats = _empty_textual_issue_stats()
    prompt_external_stats = _empty_textual_issue_stats()
    by_model: dict[str, dict[str, Any]] = {}
    variant_uses_textual_errors = variant in {"strict", "human"}

    correct = 0
    valid_correct = 0
    ordinal_total = 0
    ordinal_valid_total = 0
    ordinal_error_total = 0
    ordinal_unjudgeable_total = 0
    ordinal_missing_prediction_total = 0
    ordinal_gt_scores: list[int] = []
    ordinal_pred_scores: list[int] = []

    for record in records:
        model = record.get("model") or "unknown"
        bucket = by_model.setdefault(model, _ordinal_summary_bucket())
        bucket["total"] += 1
        bucket["error_total"] += int(bool(record.get("is_error")))
        if not record.get("is_error"):
            bucket["valid_total"] += 1
            label_source = record.get(f"pred_{variant}_label")
            if label_source is None and variant_uses_textual_errors:
                label_source = record.get(f"textual_adjudication_{variant}_label")
            label = _normalize_ordinal_label(label_source)
            if label in prediction_counts:
                prediction_counts[label] += 1
                bucket["prediction_counts"][label] += 1
            if variant_uses_textual_errors:
                _accumulate_textual_issue_stats(
                    prompt_internal_stats,
                    record.get(f"textual_adjudication_{variant}_prompt_internal_errors"),
                )
                _accumulate_textual_issue_stats(
                    prompt_external_stats,
                    record.get(f"textual_adjudication_{variant}_prompt_external_errors"),
                )
                _accumulate_textual_issue_stats(
                    bucket["textual_adjudication_prompt_internal_stats"],
                    record.get(f"textual_adjudication_{variant}_prompt_internal_errors"),
                )
                _accumulate_textual_issue_stats(
                    bucket["textual_adjudication_prompt_external_stats"],
                    record.get(f"textual_adjudication_{variant}_prompt_external_errors"),
                )

        ordinal_view = _ordinal_view(record, variant=variant)
        gt_label = ordinal_view["gt_label"]
        pred_label = ordinal_view["pred_label"]
        if gt_label is None:
            continue
        if gt_label == "UNJUDGEABLE":
            ordinal_unjudgeable_total += 1
            bucket["ordinal_unjudgeable_total"] += 1
            continue

        ordinal_total += 1
        bucket["ordinal_total"] += 1
        if record.get("is_error"):
            ordinal_error_total += 1
            bucket["ordinal_error_total"] += 1
        else:
            ordinal_valid_total += 1
            bucket["ordinal_valid_total"] += 1

        is_correct = bool(pred_label == gt_label)
        correct += int(is_correct)
        bucket["correct"] += int(is_correct)
        if not record.get("is_error"):
            valid_correct += int(is_correct)
            bucket["valid_correct"] += int(is_correct)
        confusion_bucket = confusion.setdefault(gt_label, {})
        model_confusion_bucket = bucket["confusion"].setdefault(gt_label, {})
        confusion_column = pred_label or "MISSING_PREDICTION"
        confusion_bucket[confusion_column] = int(confusion_bucket.get(confusion_column, 0)) + 1
        model_confusion_bucket[confusion_column] = int(model_confusion_bucket.get(confusion_column, 0)) + 1

        if not record.get("is_error") and ordinal_view["pred_ordinal_score"] is None:
            ordinal_missing_prediction_total += 1
            bucket["ordinal_missing_prediction_total"] += 1

        if (not record.get("is_error")) and ordinal_view["pred_ordinal_score"] is not None:
            ordinal_gt_scores.append(int(ordinal_view["gt_ordinal_score"]))
            ordinal_pred_scores.append(int(ordinal_view["pred_ordinal_score"]))
            bucket["ordinal_gt_scores"].append(int(ordinal_view["gt_ordinal_score"]))
            bucket["ordinal_pred_scores"].append(int(ordinal_view["pred_ordinal_score"]))

    spearman_correlation, pearson_correlation = _compute_ordinal_correlations(ordinal_gt_scores, ordinal_pred_scores)
    mae = None
    mse = None
    if ordinal_gt_scores and ordinal_pred_scores:
        mae = sum(abs(gt - pred) for gt, pred in zip(ordinal_gt_scores, ordinal_pred_scores)) / len(ordinal_gt_scores)
        mse = sum((gt - pred) ** 2 for gt, pred in zip(ordinal_gt_scores, ordinal_pred_scores)) / len(ordinal_gt_scores)

    summarized_by_model: dict[str, dict[str, Any]] = {}
    for model, bucket in sorted(by_model.items()):
        model_spearman, model_pearson = _compute_ordinal_correlations(bucket["ordinal_gt_scores"], bucket["ordinal_pred_scores"])
        model_mae = None
        model_mse = None
        if bucket["ordinal_gt_scores"] and bucket["ordinal_pred_scores"]:
            model_mae = sum(
                abs(gt - pred) for gt, pred in zip(bucket["ordinal_gt_scores"], bucket["ordinal_pred_scores"])
            ) / len(bucket["ordinal_gt_scores"])
            model_mse = sum(
                (gt - pred) ** 2 for gt, pred in zip(bucket["ordinal_gt_scores"], bucket["ordinal_pred_scores"])
            ) / len(bucket["ordinal_gt_scores"])
        summarized_by_model[model] = {
            "total": bucket["total"],
            "valid_total": bucket["valid_total"],
            "error_total": bucket["error_total"],
            "correct": bucket["correct"],
            "valid_correct": bucket["valid_correct"],
            "accuracy": bucket["correct"] / bucket["ordinal_total"] if bucket["ordinal_total"] else 0.0,
            "accuracy_excluding_errors": (
                bucket["valid_correct"] / bucket["ordinal_valid_total"] if bucket["ordinal_valid_total"] else 0.0
            ),
            "confusion": bucket["confusion"],
            "ordinal_total": bucket["ordinal_total"],
            "ordinal_valid_total": bucket["ordinal_valid_total"],
            "ordinal_error_total": bucket["ordinal_error_total"],
            "ordinal_unjudgeable_total": bucket["ordinal_unjudgeable_total"],
            "ordinal_missing_prediction_total": bucket["ordinal_missing_prediction_total"],
            "spearman_correlation": model_spearman,
            "pearson_correlation": model_pearson,
            "mae": model_mae,
            "mse": model_mse,
            "prediction_counts": bucket["prediction_counts"],
            "textual_adjudication_prompt_internal_stats": bucket["textual_adjudication_prompt_internal_stats"],
            "textual_adjudication_prompt_external_stats": bucket["textual_adjudication_prompt_external_stats"],
        }
        if variant_uses_textual_errors:
            summarized_by_model[model]["textual_adjudication_counts"] = bucket["prediction_counts"]

    payload = {
        "evaluation_mode": ORDINAL_EVALUATION_MODE,
        "variant": variant,
        "total": total,
        "resumed_total": resumed_total,
        "live_total": total - resumed_total,
        "valid_total": valid_total,
        "error_total": error_total,
        "correct": correct,
        "accuracy": correct / ordinal_total if ordinal_total else 0.0,
        "valid_correct": valid_correct,
        "accuracy_excluding_errors": valid_correct / ordinal_valid_total if ordinal_valid_total else 0.0,
        "confusion": confusion,
        "ordinal_total": ordinal_total,
        "ordinal_valid_total": ordinal_valid_total,
        "ordinal_error_total": ordinal_error_total,
        "ordinal_unjudgeable_total": ordinal_unjudgeable_total,
        "ordinal_missing_prediction_total": ordinal_missing_prediction_total,
        "spearman_correlation": spearman_correlation,
        "pearson_correlation": pearson_correlation,
        "mae": mae,
        "mse": mse,
        "prediction_counts": prediction_counts,
        "textual_adjudication_prompt_internal_stats": prompt_internal_stats,
        "textual_adjudication_prompt_external_stats": prompt_external_stats,
        "by_model": summarized_by_model,
    }
    if variant_uses_textual_errors:
        payload["textual_adjudication_counts"] = prediction_counts
    return payload


def _summarize_final_score_alignment(records: list[dict[str, Any]]) -> dict[str, Any]:
    gt_ratings: list[int] = []
    final_scores: list[float] = []
    projected_ratings: list[float] = []
    for record in records:
        if record.get("is_error"):
            continue
        gt_rating = _normalize_ordinal_rating(record.get("gt_rating"), explicit_rating=True)
        if gt_rating is None:
            gt_rating = _normalize_ordinal_rating(record.get("gt_score"), explicit_rating=False)
        if gt_rating not in PREDICTABLE_RATINGS:
            continue
        try:
            final_score = float(record.get("final_score"))
        except (TypeError, ValueError):
            continue
        final_score = max(0.0, min(1.0, final_score))
        gt_ratings.append(gt_rating)
        final_scores.append(final_score)
        projected_ratings.append(1.0 + (3.0 * final_score))
    spearman_correlation, pearson_correlation = _compute_ordinal_correlations(
        gt_ratings,
        final_scores,
    )
    scaled_mae = None
    scaled_mse = None
    if gt_ratings and projected_ratings:
        scaled_mae = sum(abs(gt - pred) for gt, pred in zip(gt_ratings, projected_ratings)) / len(gt_ratings)
        scaled_mse = sum((gt - pred) ** 2 for gt, pred in zip(gt_ratings, projected_ratings)) / len(gt_ratings)
    return {
        "total": len(gt_ratings),
        "spearman_correlation": spearman_correlation,
        "pearson_correlation": pearson_correlation,
        "scaled_mae": scaled_mae,
        "scaled_mse": scaled_mse,
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if _is_ordinal_dataset(records):
        return {
            "default_variant": "human",
            "strict": _summarize_ordinal_variant(records, variant="strict"),
            "human": _summarize_ordinal_variant(records, variant="human"),
            "aggregate": _summarize_ordinal_variant(records, variant="aggregate"),
            "aggregate_final_score_alignment": _summarize_final_score_alignment(records),
        }
    return _summarize_binary(records)


def _case_output_dir(*, config: BenchmarkRunConfig, row: BenchmarkRow) -> Path:
    return Path(config.output_dir) / "cases" / f"{row.testcase_id}__{row.row_id}"


def _scene_graph_output_path(*, config: BenchmarkRunConfig, testcase_id: str) -> Path:
    return Path(config.output_dir) / "scene_graphs" / f"{testcase_id}.json"


def _case_record_path(*, config: BenchmarkRunConfig, row: BenchmarkRow) -> Path:
    return Path(config.output_dir) / f"{row.testcase_id}__{row.row_id}.json"


def _scene_graph_summary_record(
    *,
    case: _SceneGraphCase,
    output_path: str,
    is_error: bool,
    resume_reused: bool = False,
    error: str = "",
) -> dict[str, Any]:
    record = {
        "testcase_id": case.testcase_id,
        "source_row_id": case.source_row_id,
        "caption": case.caption,
        "output_path": output_path,
        "is_error": bool(is_error),
        "resume_reused": bool(resume_reused),
        "progress_label": case.testcase_id,
    }
    if error:
        record["error"] = error
    return record


def summarize_scene_graph(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    error_total = sum(int(bool(record.get("is_error"))) for record in records)
    resumed_total = sum(int(bool(record.get("resume_reused"))) for record in records)
    return {
        "total": total,
        "valid_total": total - error_total,
        "error_total": error_total,
        "resumed_total": resumed_total,
        "live_total": total - resumed_total,
    }


def _load_final_report(case_output_dir: Path) -> dict[str, Any] | None:
    report_path = case_output_dir / "final_report.json"
    if not report_path.exists():
        return None
    try:
        payload = read_json(report_path)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _has_valid_textual_adjudication(
    report: dict[str, Any] | None,
    *,
    expected_human_prompt_variant: str = DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT,
) -> bool:
    if not isinstance(report, dict):
        return False
    adjudication = report.get("textual_adjudication")
    if not isinstance(adjudication, dict):
        return False
    schema_version = str(adjudication.get("schema_version", "")).strip()
    if schema_version not in {TEXTUAL_ADJUDICATION_SCHEMA_VERSION, "textual_adjudication.v5"}:
        return False
    strict_rating = _normalize_ordinal_rating(adjudication.get("strict_rating"), explicit_rating=True)
    if strict_rating is None:
        strict_rating = _normalize_ordinal_rating(adjudication.get("strict_label"), explicit_rating=True)
    human_rating = _normalize_ordinal_rating(adjudication.get("human_rating"), explicit_rating=True)
    if human_rating is None:
        human_rating = _normalize_ordinal_rating(adjudication.get("human_label"), explicit_rating=True)
    strict_label = _normalize_ordinal_label(adjudication.get("strict_label"), explicit_rating=True)
    if strict_label is None:
        strict_label = _normalize_ordinal_label(strict_rating, explicit_rating=True)
    human_label = _normalize_ordinal_label(adjudication.get("human_label"), explicit_rating=True)
    if human_label is None:
        human_label = _normalize_ordinal_label(human_rating, explicit_rating=True)
    if strict_rating not in PREDICTABLE_RATINGS or strict_label not in PREDICTABLE_ORDINAL_LABELS:
        return False
    if human_rating not in PREDICTABLE_RATINGS or human_label not in PREDICTABLE_ORDINAL_LABELS:
        return False
    strict_payload = adjudication.get("strict")
    human_payload = adjudication.get("human")
    if not isinstance(strict_payload, dict) or not isinstance(human_payload, dict):
        return False
    expected_variant = normalize_textual_human_prompt_variant(expected_human_prompt_variant)
    actual_variant = str(
        adjudication.get(
            "human_prompt_variant",
            human_payload.get("prompt_variant", DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT),
        )
    ).strip()
    if not actual_variant:
        actual_variant = DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT
    actual_variant = normalize_textual_human_prompt_variant(actual_variant)
    if actual_variant != expected_variant:
        return False
    strict_payload_rating = _normalize_ordinal_rating(strict_payload.get("rating"), explicit_rating=True)
    if strict_payload_rating is None:
        strict_payload_rating = _normalize_ordinal_rating(strict_payload.get("label"), explicit_rating=True)
    human_payload_rating = _normalize_ordinal_rating(human_payload.get("rating"), explicit_rating=True)
    if human_payload_rating is None:
        human_payload_rating = _normalize_ordinal_rating(human_payload.get("label"), explicit_rating=True)
    strict_payload_label = _normalize_ordinal_label(strict_payload.get("label"), explicit_rating=True)
    if strict_payload_label is None:
        strict_payload_label = _normalize_ordinal_label(strict_payload_rating, explicit_rating=True)
    human_payload_label = _normalize_ordinal_label(human_payload.get("label"), explicit_rating=True)
    if human_payload_label is None:
        human_payload_label = _normalize_ordinal_label(human_payload_rating, explicit_rating=True)
    if strict_payload_rating != strict_rating or strict_payload_label != strict_label:
        return False
    if human_payload_rating != human_rating or human_payload_label != human_label:
        return False
    return True


def _extract_record(payload: Any) -> dict[str, Any] | None:
    if isinstance(payload, dict):
        embedded = payload.get("record")
        if isinstance(embedded, dict):
            return embedded
        if "row_id" in payload and "testcase_id" in payload:
            return payload
    return None


def _load_existing_success_record(
    *,
    config: BenchmarkRunConfig,
    row: BenchmarkRow,
    case_output_dir: Path,
    record_path: Path,
    annotations_by_image: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    embedded_report = None
    if record_path.exists():
        try:
            payload = read_json(record_path)
        except Exception:
            payload = None
        record = _extract_record(payload)
        embedded_report = payload.get("report") if isinstance(payload, dict) else None
        if (
            isinstance(record, dict)
            and not bool(record.get("is_error"))
            and (not annotations_by_image or _record_has_dual_ordinal_fields(record))
            and _record_matches_annotation_ground_truth(
                record=record,
                row=row,
                annotations_by_image=annotations_by_image,
            )
            and (
                not config.enable_textual_adjudication
                or (
                    _normalize_ordinal_rating(
                        record.get("textual_adjudication_strict_rating", record.get("textual_adjudication_strict_label")),
                        explicit_rating=True,
                    )
                    in PREDICTABLE_RATINGS
                    and _normalize_ordinal_rating(record.get("textual_adjudication_human_rating", record.get("textual_adjudication_human_label")), explicit_rating=True)
                    in PREDICTABLE_RATINGS
                    and _has_valid_textual_adjudication(
                        embedded_report,
                        expected_human_prompt_variant=config.textual_human_prompt_variant,
                    )
                )
            )
        ):
            return {
                **record,
                "resume_reused": True,
                "resume_source": "record",
            }
    report = embedded_report if isinstance(embedded_report, dict) else _load_final_report(case_output_dir)
    if report is None:
        report = _load_final_report(case_output_dir)
    if report is None or (
        config.enable_textual_adjudication
        and not _has_valid_textual_adjudication(
            report,
            expected_human_prompt_variant=config.textual_human_prompt_variant,
        )
    ):
        return None
    record = build_record_from_report(
        row=row,
        report=report,
        output_dir=str(case_output_dir),
        score_threshold=config.score_threshold,
        annotations_by_image=annotations_by_image,
    )
    record["resume_reused"] = True
    record["resume_source"] = "final_report"
    write_json(record_path, {"record": record, "report": report})
    return record


def _load_partial_artifacts(case_output_dir: Path) -> dict[str, Any]:
    stage1_review_path = case_output_dir / "stage1_holistic_review.json"
    stage1_targets_path = case_output_dir / "stage1_targets.json"
    stage2_results_path = case_output_dir / "stage2_target_results.json"
    stage2_targets_dir = case_output_dir / "stage2_targets"
    partial = {
        "case_output_dir": str(case_output_dir),
        "stage1_holistic_review_exists": stage1_review_path.exists(),
        "stage1_targets_exists": stage1_targets_path.exists(),
        "stage2_target_results_exists": stage2_results_path.exists(),
        "completed_target_results": 0,
        "stage2_target_file_count": 0,
    }
    if stage2_results_path.exists():
        try:
            payload = read_json(stage2_results_path)
        except Exception:
            payload = []
        if isinstance(payload, list):
            partial["completed_target_results"] = len(payload)
    if stage2_targets_dir.exists():
        partial["stage2_target_file_count"] = len(list(stage2_targets_dir.glob("*.json")))
    return partial


def _build_pipeline(config: BenchmarkRunConfig) -> HolisticTargetEvaluationPipeline:
    return HolisticTargetEvaluationPipeline(
        PipelineConfig(
            output_root=str(Path(config.output_dir) / "cases"),
            expert_config_path=config.expert_config_path,
            max_targets=config.max_targets,
            main_model_version=config.main_model_version,
            credential_name=config.credential_name,
            verbose=config.verbose,
            planner_model_version=config.planner_model_version,
            expert_fallback_model_version=config.expert_fallback_model_version,
            adjudication_model_version=config.adjudication_model_version,
            enable_textual_adjudication=config.enable_textual_adjudication,
            textual_human_prompt_variant=config.textual_human_prompt_variant,
            stage1_target_prompt_variant=config.stage1_target_prompt_variant,
            stage2_planner_prompt_variant=config.stage2_planner_prompt_variant,
            controller_budgets=config.controller_budgets,
            visual_expert_runtime=config.visual_expert_runtime,
        )
    )


def _load_scene_graph_cases(config: BenchmarkRunConfig) -> list[_SceneGraphCase]:
    rows = load_jsonl_rows(config.jsonl_path)
    ordered_case_ids: list[str] = []
    by_case: dict[str, dict[str, Any]] = {}
    for raw_row in rows:
        testcase_id = str(raw_row.get("testcase_id", "")).strip()
        if not testcase_id:
            continue
        caption = str(raw_row.get("caption", "")).strip()
        row_id = int(raw_row.get("id"))
        existing = by_case.get(testcase_id)
        if existing is None:
            ordered_case_ids.append(testcase_id)
            by_case[testcase_id] = {
                "caption": caption,
                "source_row_id": row_id,
                "caption_mismatch": "",
            }
            continue
        if caption != str(existing["caption"]) and not str(existing.get("caption_mismatch", "")).strip():
            existing["caption_mismatch"] = (
                f"Caption mismatch across rows for testcase_id={testcase_id}: "
                f"first_row_id={existing['source_row_id']} caption={existing['caption']!r}; "
                f"conflicting_row_id={row_id} caption={caption!r}"
            )
    if config.limit_cases is not None:
        ordered_case_ids = ordered_case_ids[: int(config.limit_cases)]
    if config.max_rows is not None:
        ordered_case_ids = ordered_case_ids[: int(config.max_rows)]
    return [
        _SceneGraphCase(
            index=index,
            testcase_id=testcase_id,
            caption=str(by_case[testcase_id]["caption"]),
            source_row_id=int(by_case[testcase_id]["source_row_id"]),
            caption_mismatch=str(by_case[testcase_id].get("caption_mismatch", "")).strip(),
        )
        for index, testcase_id in enumerate(ordered_case_ids, start=1)
    ]


def _existing_scene_graph_is_valid(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        payload = read_json(path)
    except Exception:
        return False
    return (
        isinstance(payload, dict)
        and isinstance(payload.get("nodes"), list)
        and isinstance(payload.get("edges"), list)
    )


def _generate_scene_graph_payload(*, caption: str, config: BenchmarkRunConfig) -> dict[str, Any]:
    client = RepoGPTClient(
        GPTClientConfig(
            model_version=config.main_model_version,
            credential_name=config.credential_name,
            max_output_tokens=SCENE_GRAPH_MAX_OUTPUT_TOKENS,
            max_attempts=5,
            retry_backoff_seconds=1.0,
        )
    )
    if not client.available():
        raise RuntimeError("Scene-graph generation requires BASE_URL and API_KEY.")
    payload = client.generate_json(
        system_prompt=SCENE_GRAPH_PROMPT,
        user_text=(
            "Convert this caption into one Scene Graph JSON object that follows the required schema.\n\n"
            f"Caption:\n{caption}"
        ),
        max_output_tokens=SCENE_GRAPH_MAX_OUTPUT_TOKENS,
    )
    if not isinstance(payload, dict):
        raise RuntimeError("Scene-graph generation returned non-dict JSON.")
    if not isinstance(payload.get("nodes"), list) or not isinstance(payload.get("edges"), list):
        raise RuntimeError("Scene-graph generation returned JSON without list-valued nodes/edges.")
    normalized = dict(payload)
    normalized.setdefault("caption", caption)
    reasoning_trace = normalized.get("reasoning_trace")
    if not isinstance(reasoning_trace, dict):
        reasoning_trace = {"input_caption": caption}
    else:
        reasoning_trace = dict(reasoning_trace)
        reasoning_trace.setdefault("input_caption", caption)
    normalized["reasoning_trace"] = reasoning_trace
    return normalized


def _run_scene_graph_case(*, config: BenchmarkRunConfig, case: _SceneGraphCase) -> dict[str, Any]:
    output_path = _scene_graph_output_path(config=config, testcase_id=case.testcase_id)
    payload = _generate_scene_graph_payload(caption=case.caption, config=config)
    write_json(output_path, payload)
    return {
        "output_path": str(output_path),
    }


def _detect_visible_gpu_ids() -> tuple[int, ...]:
    try:
        import torch

        count = int(torch.cuda.device_count())
    except Exception:
        return ()
    if count <= 0:
        return ()
    return tuple(range(count))


def _worker_gpu_slots(config: BenchmarkRunConfig) -> tuple[int, ...]:
    configured_gpu_ids = tuple(int(gpu_id) for gpu_id in config.benchmark_runtime.gpu_ids)
    gpu_ids = configured_gpu_ids or _detect_visible_gpu_ids()
    if not gpu_ids:
        return ()
    workers_per_gpu = max(1, int(config.benchmark_runtime.workers_per_gpu))
    slots: list[int] = []
    for _ in range(workers_per_gpu):
        slots.extend(gpu_ids)
    return tuple(slots)


def _override_cuda_device(device: str, gpu_id: int | None) -> str:
    if gpu_id is None:
        return device
    text = str(device).strip()
    if not text.lower().startswith("cuda"):
        return device
    return f"cuda:{gpu_id}"


def _config_for_worker(config: BenchmarkRunConfig, assigned_gpu_id: int | None) -> BenchmarkRunConfig:
    runtime_config = config.visual_expert_runtime
    worker_runtime = replace(
        runtime_config,
        groundingdino_device=_override_cuda_device(runtime_config.groundingdino_device, assigned_gpu_id),
        sam3_device=_override_cuda_device(runtime_config.sam3_device, assigned_gpu_id),
        depth_anything_v3_device=_override_cuda_device(runtime_config.depth_anything_v3_device, assigned_gpu_id),
    )
    return replace(config, visual_expert_runtime=worker_runtime)


def _normalize_stage(stage: str) -> str:
    text = str(stage or "all").strip().lower()
    if text in {"all", "scene_graph", "stage1", "stage2", "aggregate"}:
        return text
    raise ValueError(f"Unsupported benchmark stage: {stage!r}")


def _stage1_record_path(*, config: BenchmarkRunConfig, row: BenchmarkRow) -> Path:
    return Path(config.output_dir) / "stage1_rows" / f"{row.testcase_id}__{row.row_id}.json"


def _stage2_target_result_path(*, config: BenchmarkRunConfig, row: BenchmarkRow, target_id: str) -> Path:
    return _case_output_dir(config=config, row=row) / "stage2_targets" / f"{target_id}.json"


def _stage2_summary_record(
    *,
    job: _Stage2TargetJob,
    is_error: bool,
    output_dir: str,
    resume_reused: bool = False,
    error: str = "",
    retryable: bool = False,
    timeout_scope: str = "",
) -> dict[str, Any]:
    record = {
        "row_id": job.row.row_id,
        "testcase_id": job.row.testcase_id,
        "target_id": job.target_id,
        "target_order": job.target_order,
        "model": job.row.model,
        "img_path": job.row.image_path,
        "output_dir": output_dir,
        "is_error": bool(is_error),
        "resume_reused": bool(resume_reused),
        "retryable": bool(retryable),
        "progress_label": f"{job.row.testcase_id}__{job.row.row_id}:{job.target_id}",
    }
    if error:
        record["error"] = error
    if timeout_scope:
        record["timeout_scope"] = timeout_scope
    return record


def _stage1_summary_record(
    *,
    row: BenchmarkRow,
    output_dir: str,
    is_error: bool,
    selected_target_count: int = 0,
    resume_reused: bool = False,
    error: str = "",
) -> dict[str, Any]:
    record = {
        "row_id": row.row_id,
        "testcase_id": row.testcase_id,
        "model": row.model,
        "img_path": row.image_path,
        "output_dir": output_dir,
        "selected_target_count": int(selected_target_count),
        "is_error": bool(is_error),
        "resume_reused": bool(resume_reused),
        "progress_label": f"{row.testcase_id}__{row.row_id}",
    }
    if error:
        record["error"] = error
    return record


def _run_scene_graph_benchmark(config: BenchmarkRunConfig) -> dict[str, Any]:
    cases = _load_scene_graph_cases(config)
    progress = BenchmarkProgressTracker(total=len(cases), enabled=config.show_progress, show_accuracy=False)
    records_by_index: dict[int, dict[str, Any]] = {}
    pending_cases: list[_SceneGraphCase] = []
    for case in cases:
        output_path = _scene_graph_output_path(config=config, testcase_id=case.testcase_id)
        if case.caption_mismatch:
            records_by_index[case.index] = _scene_graph_summary_record(
                case=case,
                output_path=str(output_path),
                is_error=True,
                error=f"RuntimeError: {case.caption_mismatch}",
            )
            continue
        if config.resume and _existing_scene_graph_is_valid(output_path):
            records_by_index[case.index] = _scene_graph_summary_record(
                case=case,
                output_path=str(output_path),
                is_error=False,
                resume_reused=True,
            )
            continue
        pending_cases.append(case)

    progress.start()
    try:
        for record in [records_by_index[index] for index in sorted(records_by_index)]:
            if record.get("is_error"):
                progress.log_event(
                    f"[benchmark] scene_graph error testcase_id={record['testcase_id']} "
                    f"error={record.get('error', '')}"
                )
            progress.update(record=record)

        worker_count = min(max(1, int(config.max_workers)), len(pending_cases)) if pending_cases else 0
        if worker_count > 0:
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(_run_scene_graph_case, config=config, case=case): case
                    for case in pending_cases
                }
                for future in as_completed(futures):
                    case = futures[future]
                    output_path = _scene_graph_output_path(config=config, testcase_id=case.testcase_id)
                    try:
                        result = future.result()
                        record = _scene_graph_summary_record(
                            case=case,
                            output_path=str(result.get("output_path", output_path)),
                            is_error=False,
                        )
                    except Exception as exc:
                        record = _scene_graph_summary_record(
                            case=case,
                            output_path=str(output_path),
                            is_error=True,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        progress.log_event(
                            f"[benchmark] scene_graph error testcase_id={case.testcase_id} "
                            f"error={record.get('error', '')}"
                        )
                    records_by_index[case.index] = record
                    progress.update(record=record)
    finally:
        progress.close()

    records = [records_by_index[index] for index in sorted(records_by_index)]
    payload = {
        "config": config.__dict__,
        "stage": "scene_graph",
        "summary": summarize_scene_graph(records),
        "records": records,
    }
    write_json(Path(config.output_dir) / "scene_graph_summary.json", payload)
    return payload


def summarize_stage1(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    error_total = sum(int(bool(record.get("is_error"))) for record in records)
    resumed_total = sum(int(bool(record.get("resume_reused"))) for record in records)
    selected_target_total = sum(int(record.get("selected_target_count", 0) or 0) for record in records if not record.get("is_error"))
    valid_records = [record for record in records if not record.get("is_error")]
    selected_counts = sorted(int(record.get("selected_target_count", 0) or 0) for record in valid_records)
    return {
        "total": total,
        "valid_total": len(valid_records),
        "error_total": error_total,
        "resumed_total": resumed_total,
        "live_total": total - resumed_total,
        "selected_target_total": selected_target_total,
        "selected_target_mean": (selected_target_total / len(valid_records)) if valid_records else 0.0,
        "selected_target_median": selected_counts[len(selected_counts) // 2] if selected_counts else 0,
    }


def summarize_stage2(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    error_total = sum(int(bool(record.get("is_error"))) for record in records)
    resumed_total = sum(int(bool(record.get("resume_reused"))) for record in records)
    retryable_total = sum(int(bool(record.get("retryable"))) for record in records)
    by_timeout_scope: dict[str, int] = {}
    for record in records:
        scope = str(record.get("timeout_scope", "")).strip()
        if not scope:
            continue
        by_timeout_scope[scope] = by_timeout_scope.get(scope, 0) + 1
    return {
        "total": total,
        "valid_total": total - error_total,
        "error_total": error_total,
        "resumed_total": resumed_total,
        "live_total": total - resumed_total,
        "retryable_total": retryable_total,
        "timeout_scopes": by_timeout_scope,
    }


def _load_existing_stage1_success_record(*, config: BenchmarkRunConfig, row: BenchmarkRow) -> dict[str, Any] | None:
    record_path = _stage1_record_path(config=config, row=row)
    if record_path.exists():
        try:
            payload = read_json(record_path)
        except Exception:
            payload = None
        record = _extract_record(payload)
        if isinstance(record, dict) and not bool(record.get("is_error")):
            return {**record, "resume_reused": True}
    case_output_dir = _case_output_dir(config=config, row=row)
    review_path = case_output_dir / "stage1_holistic_review.json"
    targets_path = case_output_dir / "stage1_targets.json"
    if not review_path.exists() or not targets_path.exists():
        return None
    try:
        targets_payload = read_json(targets_path)
    except Exception:
        return None
    if not isinstance(targets_payload, dict):
        return None
    selected_target_count = len(targets_payload.get("selected_targets", [])) if isinstance(targets_payload.get("selected_targets", []), list) else 0
    record = _stage1_summary_record(
        row=row,
        output_dir=str(case_output_dir),
        is_error=False,
        selected_target_count=selected_target_count,
        resume_reused=True,
    )
    write_json(record_path, {"record": record})
    return record


def _load_stage2_jobs(*, config: BenchmarkRunConfig, rows: list[BenchmarkRow], emit_log) -> list[_Stage2TargetJob]:
    jobs: list[_Stage2TargetJob] = []
    index = 0
    for row in rows:
        targets_path = _case_output_dir(config=config, row=row) / "stage1_targets.json"
        if not targets_path.exists():
            emit_log(
                f"[benchmark] stage2 skip testcase_id={row.testcase_id} row_id={row.row_id} "
                "reason=missing_stage1_targets"
            )
            continue
        try:
            payload = read_json(targets_path)
        except Exception as exc:
            emit_log(
                f"[benchmark] stage2 skip testcase_id={row.testcase_id} row_id={row.row_id} "
                f"reason=invalid_stage1_targets error={type(exc).__name__}: {exc}"
            )
            continue
        if not isinstance(payload, dict):
            emit_log(
                f"[benchmark] stage2 skip testcase_id={row.testcase_id} row_id={row.row_id} "
                "reason=invalid_stage1_targets_payload"
            )
            continue
        scene_graph_path = str(Path(config.scene_graph_dir) / f"{row.testcase_id}.json")
        selected_targets = payload.get("selected_targets", [])
        if not isinstance(selected_targets, list):
            continue
        for target_order, target_payload in enumerate(selected_targets, start=1):
            if not isinstance(target_payload, dict):
                continue
            target_id = str(target_payload.get("target_id", "")).strip()
            if not target_id:
                continue
            index += 1
            jobs.append(
                _Stage2TargetJob(
                    index=index,
                    row=row,
                    scene_graph_path=scene_graph_path,
                    target_id=target_id,
                    target_order=target_order,
                )
            )
    return jobs


def _load_existing_stage2_success_record(*, config: BenchmarkRunConfig, job: _Stage2TargetJob) -> dict[str, Any] | None:
    path = _stage2_target_result_path(config=config, row=job.row, target_id=job.target_id)
    if not path.exists():
        return None
    try:
        payload = read_json(path)
    except Exception:
        return None
    if not isinstance(payload, dict) or bool(payload.get("is_error")):
        return None
    return _stage2_summary_record(
        job=job,
        is_error=False,
        output_dir=str(_case_output_dir(config=config, row=job.row)),
        resume_reused=True,
    )


def _write_stage2_error_file(
    *,
    config: BenchmarkRunConfig,
    job: _Stage2TargetJob,
    error: Exception | str,
    retryable: bool = True,
    timeout_scope: str = "",
) -> None:
    error_text = str(error).strip()
    if isinstance(error, Exception) and not error_text.startswith(f"{type(error).__name__}:"):
        error_text = f"{type(error).__name__}: {error_text}"
    write_json(
        _stage2_target_result_path(config=config, row=job.row, target_id=job.target_id),
        {
            "is_error": True,
            "retryable": bool(retryable),
            "target_id": job.target_id,
            "target_order": job.target_order,
            "error": error_text,
            "timeout_scope": timeout_scope,
        },
    )


def _load_stage2_result_message_from_file(
    *,
    config: BenchmarkRunConfig,
    job: _Stage2TargetJob,
) -> dict[str, Any] | None:
    path = _stage2_target_result_path(config=config, row=job.row, target_id=job.target_id)
    if not path.exists():
        return None
    try:
        payload = read_json(path)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    return {
        "kind": "stage2_target_result",
        "index": job.index,
        "ok": not bool(payload.get("is_error")),
        "is_error": bool(payload.get("is_error")),
        "target_id": job.target_id,
        "target_order": job.target_order,
        "error": str(payload.get("error", "")).strip(),
        "timeout_scope": str(payload.get("timeout_scope", "")).strip(),
        "from_result_file": True,
    }


def _benchmark_worker_loop(
    *,
    worker_id: int,
    config: BenchmarkRunConfig,
    task_queue,
    result_queue,
) -> None:
    try:
        pipeline = _build_pipeline(config)
    except Exception as exc:
        result_queue.put(
            {
                "kind": "worker_init_error",
                "worker_id": worker_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return

    result_queue.put(
        {
            "kind": "worker_ready",
            "worker_id": worker_id,
        }
    )
    while True:
        task = task_queue.get()
        if task is None:
            return
        index = int(task["index"])
        row = task["row"]
        scene_graph_path = str(task["scene_graph_path"])
        stage = str(task.get("stage", "row"))
        try:
            if stage == "stage1":
                payload = pipeline.run_stage1(
                    scene_graph_path=scene_graph_path,
                    image_ref=row.image_path,
                    benchmark_row=row,
                )
                result_queue.put(
                    {
                        "kind": "stage1_result",
                        "worker_id": worker_id,
                        "index": index,
                        "ok": True,
                        "output_dir": payload["output_dir"],
                        "selected_target_count": len(payload["selected_targets"]),
                    }
                )
                continue
            if stage == "stage2":
                target_id = str(task["target_id"])
                target_order = int(task["target_order"])
                envelope = pipeline.run_stage2_target(
                    scene_graph_path=scene_graph_path,
                    image_ref=row.image_path,
                    benchmark_row=row,
                    target_id=target_id,
                    target_order=target_order,
                    treat_timeout_as_error=True,
                )
                result_queue.put(
                    {
                        "kind": "stage2_target_result",
                        "worker_id": worker_id,
                        "index": index,
                        "ok": not bool(envelope.get("is_error")),
                        "target_id": target_id,
                        "target_order": target_order,
                        "is_error": bool(envelope.get("is_error")),
                        "error": str(envelope.get("error", "")),
                    }
                )
                continue
            if stage == "aggregate":
                report = pipeline.run_aggregate(
                    scene_graph_path=scene_graph_path,
                    image_ref=row.image_path,
                    benchmark_row=row,
                )
                result_queue.put(
                    {
                        "kind": "aggregate_result",
                        "worker_id": worker_id,
                        "index": index,
                        "ok": True,
                        "output_dir": str(Path(pipeline.config.output_root) / f"{row.testcase_id}__{row.row_id}"),
                        "summary_verdict": str(report.get("summary_verdict", "")),
                        "final_score": float(report.get("final_score", 0.0)),
                    }
                )
                continue
            artifacts = pipeline.run(
                scene_graph_path=scene_graph_path,
                image_ref=row.image_path,
                benchmark_row=row,
            )
            result_queue.put(
                {
                    "kind": "row_result",
                    "worker_id": worker_id,
                    "index": index,
                    "ok": True,
                    "output_dir": artifacts.output_dir,
                }
            )
        except Exception as exc:
            result_queue.put(
                {
                    "kind": f"{stage}_result" if stage in {"stage1", "stage2", "aggregate"} else "row_result",
                    "worker_id": worker_id,
                    "index": index,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "target_id": str(task.get("target_id", "")),
                    "target_order": int(task.get("target_order", 0) or 0),
                }
            )


def _stage2_target_worker(
    *,
    worker_id: int,
    config: BenchmarkRunConfig,
    result_queue,
    index: int,
    row: BenchmarkRow,
    scene_graph_path: str,
    target_id: str,
    target_order: int,
) -> None:
    try:
        pipeline = _build_pipeline(config)
    except Exception as exc:
        result_queue.put(
            {
                "kind": "worker_init_error",
                "worker_id": worker_id,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return

    try:
        envelope = pipeline.run_stage2_target(
            scene_graph_path=scene_graph_path,
            image_ref=row.image_path,
            benchmark_row=row,
            target_id=target_id,
            target_order=target_order,
            treat_timeout_as_error=True,
        )
        result_queue.put(
            {
                "kind": "stage2_target_result",
                "worker_id": worker_id,
                "index": index,
                "ok": not bool(envelope.get("is_error")),
                "target_id": target_id,
                "target_order": target_order,
                "is_error": bool(envelope.get("is_error")),
                "error": str(envelope.get("error", "")),
            }
        )
    except Exception as exc:
        result_queue.put(
            {
                "kind": "stage2_target_result",
                "worker_id": worker_id,
                "index": index,
                "ok": False,
                "target_id": target_id,
                "target_order": target_order,
                "is_error": True,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )


def run_benchmark(config: BenchmarkRunConfig) -> dict[str, Any]:
    stage = _normalize_stage(config.stage)
    if stage == "all":
        _run_stage1_benchmark(config)
        _run_stage2_benchmark(config)
        return _run_aggregate_benchmark(config)
    if stage == "scene_graph":
        return _run_scene_graph_benchmark(config)
    if stage == "stage1":
        return _run_stage1_benchmark(config)
    if stage == "stage2":
        return _run_stage2_benchmark(config)
    return _run_aggregate_benchmark(config)


def _run_stage1_benchmark(config: BenchmarkRunConfig) -> dict[str, Any]:
    rows = load_aligned_benchmark_rows(
        jsonl_path=config.jsonl_path,
        scene_graph_dir=config.scene_graph_dir,
        limit_cases=config.limit_cases,
        max_rows=config.max_rows,
    )
    console = VerboseConsole(config.verbose)
    progress = BenchmarkProgressTracker(total=len(rows), enabled=config.show_progress, show_accuracy=False)

    def emit_row_error(message: str) -> None:
        progress.log_event(message)

    records_by_index: dict[int, dict[str, Any]] = {}
    pending_jobs: deque[tuple[int, BenchmarkRow]] = deque()
    for index, row in enumerate(rows, start=1):
        if config.resume:
            resumed_record = _load_existing_stage1_success_record(config=config, row=row)
            if resumed_record is not None:
                records_by_index[index] = resumed_record
                continue
        pending_jobs.append((index, row))

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    requested_worker_count = min(max(1, int(config.max_workers)), len(pending_jobs)) if pending_jobs else 0
    gpu_slots = _worker_gpu_slots(config)
    worker_count = requested_worker_count
    if gpu_slots:
        worker_count = min(worker_count, len(gpu_slots))
        if requested_worker_count > worker_count:
            console.emit(
                f"[benchmark] reducing max_workers from {requested_worker_count} to {worker_count} "
                f"to respect gpu slots={list(gpu_slots)}"
            )
    workers: dict[int, _WorkerSlot] = {}

    def spawn_worker(worker_id: int) -> _WorkerSlot:
        task_queue = ctx.Queue(maxsize=1)
        assigned_gpu_id = gpu_slots[worker_id - 1] if gpu_slots and worker_id - 1 < len(gpu_slots) else None
        worker_config = _config_for_worker(config, assigned_gpu_id)
        process = ctx.Process(
            target=_benchmark_worker_loop,
            kwargs={
                "worker_id": worker_id,
                "config": worker_config,
                "task_queue": task_queue,
                "result_queue": result_queue,
            },
        )
        process.start()
        slot = _WorkerSlot(
            worker_id=worker_id,
            process=process,
            task_queue=task_queue,
            assigned_gpu_id=assigned_gpu_id,
        )
        workers[worker_id] = slot
        console.emit(
            f"[benchmark] spawn worker_id={worker_id} assigned_gpu="
            f"{assigned_gpu_id if assigned_gpu_id is not None else 'default'}"
        )
        return slot

    def stop_worker(slot: _WorkerSlot) -> None:
        try:
            if slot.process.is_alive():
                slot.task_queue.put_nowait(None)
                slot.process.join(timeout=float(config.benchmark_runtime.kill_grace_seconds))
        except Exception:
            pass
        if slot.process.is_alive() and slot.task_queue is None:
            slot.process.join(timeout=float(config.benchmark_runtime.kill_grace_seconds))
        if slot.process.is_alive():
            slot.process.terminate()
            slot.process.join(timeout=float(config.benchmark_runtime.kill_grace_seconds))
        if slot.process.is_alive():
            slot.process.kill()
            slot.process.join(timeout=1.0)

    def respawn_worker(worker_id: int) -> _WorkerSlot:
        previous = workers.pop(worker_id, None)
        if previous is not None:
            stop_worker(previous)
        return spawn_worker(worker_id)

    def assign_pending(slot: _WorkerSlot) -> None:
        if not slot.ready or slot.current_row is not None or not pending_jobs:
            return
        index, row = pending_jobs.popleft()
        slot.current_index = index
        slot.current_row = row
        slot.started_at = time.monotonic()
        scene_graph_path = str(Path(config.scene_graph_dir) / f"{row.testcase_id}.json")
        slot.task_queue.put(
            {
                "stage": "stage1",
                "index": index,
                "row": row,
                "scene_graph_path": scene_graph_path,
            }
        )

    def finalize_row_result(index: int, row: BenchmarkRow, child_result: dict[str, Any]) -> dict[str, Any]:
        case_output_dir = _case_output_dir(config=config, row=row)
        record_path = _stage1_record_path(config=config, row=row)
        review_path = case_output_dir / "stage1_holistic_review.json"
        targets_path = case_output_dir / "stage1_targets.json"
        if child_result.get("ok", False) and review_path.exists() and targets_path.exists():
            targets_payload = read_json(targets_path)
            selected_target_count = len(targets_payload.get("selected_targets", [])) if isinstance(targets_payload, dict) and isinstance(targets_payload.get("selected_targets", []), list) else 0
            record = _stage1_summary_record(
                row=row,
                output_dir=str(case_output_dir),
                is_error=False,
                selected_target_count=selected_target_count,
            )
            write_json(record_path, {"record": record})
            return record

        if child_result.get("ok", False):
            error = RuntimeError("Worker finished without producing stage1 artifacts.")
        else:
            error = RuntimeError(str(child_result.get("error", "Worker failed without stage1 artifacts.")))
        error_record = _stage1_summary_record(
            row=row,
            output_dir=str(case_output_dir),
            is_error=True,
            error=f"{type(error).__name__}: {error}",
        )
        write_json(record_path, {"record": error_record})
        emit_row_error(
            f"[benchmark] stage1 error testcase_id={row.testcase_id} row_id={row.row_id} "
            f"benchmark_model={row.model} error={error_record.get('error', '')}"
        )
        return error_record

    def record_timeout(slot: _WorkerSlot) -> dict[str, Any]:
        assert slot.current_row is not None
        row = slot.current_row
        case_output_dir = _case_output_dir(config=config, row=row)
        record_path = _stage1_record_path(config=config, row=row)
        error_record = _stage1_summary_record(
            row=row,
            output_dir=str(case_output_dir),
            is_error=True,
            error=(
                "RuntimeError: Row exceeded "
                f"max_row_seconds={config.benchmark_runtime.max_row_seconds} "
                "during stage1 and the worker subprocess was terminated."
            ),
        )
        write_json(record_path, {"record": error_record})
        emit_row_error(
            f"[benchmark] stage1 timeout testcase_id={row.testcase_id} row_id={row.row_id} "
            f"after={time.monotonic() - slot.started_at:.3f}s error={error_record.get('error', '')}"
        )
        return error_record

    progress.start()
    try:
        for record in [records_by_index[index] for index in sorted(records_by_index)]:
            progress.update(record=record)

        for worker_id in range(1, worker_count + 1):
            spawn_worker(worker_id)

        while len(records_by_index) < len(rows):
            for slot in list(workers.values()):
                if slot.ready:
                    assign_pending(slot)

            try:
                message = result_queue.get(timeout=0.5)
            except queue.Empty:
                message = None

            if message is not None:
                kind = str(message.get("kind", ""))
                worker_id = int(message.get("worker_id"))
                slot = workers.get(worker_id)
                if kind == "worker_ready":
                    if slot is not None:
                        slot.ready = True
                        assign_pending(slot)
                    continue
                if kind == "worker_init_error":
                    error = RuntimeError(str(message.get("error", "Worker initialization failed.")))
                    emit_row_error(f"[benchmark] fatal worker_init_error error={error}")
                    for existing in list(workers.values()):
                        stop_worker(existing)
                    raise error
                if kind == "stage1_result" and slot is not None and slot.current_row is not None:
                    index = slot.current_index
                    row = slot.current_row
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    record = finalize_row_result(index, row, message)
                    records_by_index[index] = record
                    progress.update(record=record)
                    assign_pending(slot)

            for worker_id, slot in list(workers.items()):
                if slot.current_row is None and not slot.process.is_alive() and pending_jobs:
                    respawn_worker(worker_id)
                    continue
                if slot.current_row is None:
                    continue
                elapsed = time.monotonic() - slot.started_at
                if elapsed >= float(config.benchmark_runtime.max_row_seconds):
                    record = record_timeout(slot)
                    records_by_index[slot.current_index] = record
                    progress.update(record=record)
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    replacement = respawn_worker(worker_id)
                    continue
                if not slot.process.is_alive():
                    row = slot.current_row
                    index = slot.current_index
                    case_output_dir = _case_output_dir(config=config, row=row)
                    record_path = _stage1_record_path(config=config, row=row)
                    error_record = _stage1_summary_record(
                        row=row,
                        output_dir=str(case_output_dir),
                        is_error=True,
                        error="RuntimeError: Worker process exited unexpectedly during stage1 execution.",
                    )
                    write_json(record_path, {"record": error_record})
                    emit_row_error(
                        f"[benchmark] stage1 error testcase_id={row.testcase_id} row_id={row.row_id} "
                        f"benchmark_model={row.model} error={error_record['error']}"
                    )
                    records_by_index[index] = error_record
                    progress.update(record=error_record)
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    respawn_worker(worker_id)
    finally:
        progress.close()
        for slot in list(workers.values()):
            stop_worker(slot)

    records = [records_by_index[index] for index in sorted(records_by_index)]
    summary = summarize_stage1(records)
    payload = {
        "config": config.__dict__,
        "stage": "stage1",
        "summary": summary,
        "records": records,
    }
    write_json(Path(config.output_dir) / "stage1_summary.json", payload)
    return payload


def _run_stage2_benchmark(config: BenchmarkRunConfig) -> dict[str, Any]:
    rows = load_aligned_benchmark_rows(
        jsonl_path=config.jsonl_path,
        scene_graph_dir=config.scene_graph_dir,
        limit_cases=config.limit_cases,
        max_rows=config.max_rows,
    )
    console = VerboseConsole(config.verbose)
    jobs = _load_stage2_jobs(config=config, rows=rows, emit_log=console.emit)
    progress = BenchmarkProgressTracker(total=len(jobs), enabled=config.show_progress, show_accuracy=False)
    records_by_index: dict[int, dict[str, Any]] = {}
    pending_jobs: deque[_Stage2TargetJob] = deque()
    for job in jobs:
        if config.resume:
            resumed_record = _load_existing_stage2_success_record(config=config, job=job)
            if resumed_record is not None:
                records_by_index[job.index] = resumed_record
                continue
        pending_jobs.append(job)

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    requested_worker_count = min(max(1, int(config.max_workers)), len(pending_jobs)) if pending_jobs else 0
    gpu_slots = _worker_gpu_slots(config)
    worker_count = requested_worker_count
    if gpu_slots:
        worker_count = min(worker_count, len(gpu_slots))
        if requested_worker_count > worker_count:
            console.emit(
                f"[benchmark] reducing max_workers from {requested_worker_count} to {worker_count} "
                f"to respect gpu slots={list(gpu_slots)}"
            )
    workers: dict[int, _WorkerSlot] = {}

    def emit_target_error(message: str) -> None:
        progress.log_event(message)

    def spawn_worker(worker_id: int) -> _WorkerSlot:
        task_queue = ctx.Queue(maxsize=1)
        assigned_gpu_id = gpu_slots[worker_id - 1] if gpu_slots and worker_id - 1 < len(gpu_slots) else None
        worker_config = _config_for_worker(config, assigned_gpu_id)
        process = ctx.Process(
            target=_benchmark_worker_loop,
            kwargs={
                "worker_id": worker_id,
                "config": worker_config,
                "task_queue": task_queue,
                "result_queue": result_queue,
            },
        )
        process.start()
        slot = _WorkerSlot(
            worker_id=worker_id,
            process=process,
            task_queue=task_queue,
            assigned_gpu_id=assigned_gpu_id,
        )
        workers[worker_id] = slot
        console.emit(
            f"[benchmark] spawn worker_id={worker_id} assigned_gpu="
            f"{assigned_gpu_id if assigned_gpu_id is not None else 'default'}"
        )
        return slot

    def stop_worker(slot: _WorkerSlot) -> None:
        try:
            if slot.process.is_alive():
                slot.task_queue.put_nowait(None)
                slot.process.join(timeout=float(config.benchmark_runtime.kill_grace_seconds))
        except Exception:
            pass
        if slot.process.is_alive():
            slot.process.terminate()
            slot.process.join(timeout=float(config.benchmark_runtime.kill_grace_seconds))
        if slot.process.is_alive():
            slot.process.kill()
            slot.process.join(timeout=1.0)

    def respawn_worker(worker_id: int) -> _WorkerSlot | None:
        previous = workers.pop(worker_id, None)
        if previous is not None:
            stop_worker(previous)
        return spawn_worker(worker_id)

    def assign_pending(slot: _WorkerSlot) -> None:
        if not slot.ready or slot.current_row is not None or not pending_jobs:
            return
        job = pending_jobs.popleft()
        result_path = _stage2_target_result_path(config=config, row=job.row, target_id=job.target_id)
        if result_path.exists():
            try:
                result_path.unlink()
            except OSError:
                pass
        slot.current_index = job.index
        slot.current_row = job.row
        slot.started_at = time.monotonic()
        slot.task_queue.put(
            {
                "stage": "stage2",
                "index": job.index,
                "row": job.row,
                "scene_graph_path": job.scene_graph_path,
                "target_id": job.target_id,
                "target_order": job.target_order,
            }
        )
        console.emit(
            f"[benchmark] assign worker_id={slot.worker_id} assigned_gpu="
            f"{slot.assigned_gpu_id if slot.assigned_gpu_id is not None else 'default'} "
            f"target_id={job.target_id}"
        )

    def finalize_target_result(job: _Stage2TargetJob, child_result: dict[str, Any]) -> dict[str, Any]:
        output_dir = str(_case_output_dir(config=config, row=job.row))
        error_text = str(child_result.get("error", "")).strip()
        if child_result.get("ok", False) and not child_result.get("is_error", False):
            return _stage2_summary_record(job=job, is_error=False, output_dir=output_dir)
        if not error_text:
            error_text = "RuntimeError: Stage 2 target failed without error details."
        _write_stage2_error_file(
            config=config,
            job=job,
            error=error_text,
            retryable=True,
            timeout_scope=str(child_result.get("timeout_scope", "")),
        )
        record = _stage2_summary_record(
            job=job,
            is_error=True,
            output_dir=output_dir,
            error=error_text,
            retryable=True,
            timeout_scope=str(child_result.get("timeout_scope", "")),
        )
        emit_target_error(
            f"[benchmark] stage2 error testcase_id={job.row.testcase_id} row_id={job.row.row_id} "
            f"target_id={job.target_id} error={error_text}"
        )
        return record

    def record_timeout(job: _Stage2TargetJob, elapsed_seconds: float) -> dict[str, Any]:
        error = RuntimeError(
            "Target worker exceeded "
            f"max_row_seconds={config.benchmark_runtime.max_row_seconds} "
            "and the worker subprocess was terminated."
        )
        _write_stage2_error_file(config=config, job=job, error=error, retryable=True, timeout_scope="target_worker")
        record = _stage2_summary_record(
            job=job,
            is_error=True,
            output_dir=str(_case_output_dir(config=config, row=job.row)),
            error=f"{type(error).__name__}: {error}",
            retryable=True,
            timeout_scope="target_worker",
        )
        emit_target_error(
            f"[benchmark] stage2 timeout testcase_id={job.row.testcase_id} row_id={job.row.row_id} "
            f"target_id={job.target_id} after={elapsed_seconds:.3f}s error={record['error']}"
        )
        return record

    progress.start()
    try:
        for record in [records_by_index[index] for index in sorted(records_by_index)]:
            progress.update(record=record)
        for worker_id in range(1, worker_count + 1):
            spawn_worker(worker_id)
        job_by_index = {job.index: job for job in jobs}
        while len(records_by_index) < len(jobs):
            for slot in list(workers.values()):
                if slot.ready:
                    assign_pending(slot)

            try:
                message = result_queue.get(timeout=0.5)
            except queue.Empty:
                message = None

            if message is not None:
                kind = str(message.get("kind", ""))
                worker_id = int(message.get("worker_id"))
                slot = workers.get(worker_id)
                if kind == "worker_ready":
                    if slot is not None:
                        slot.ready = True
                        assign_pending(slot)
                    continue
                if kind == "worker_init_error":
                    error = RuntimeError(str(message.get("error", "Worker initialization failed.")))
                    emit_target_error(f"[benchmark] fatal worker_init_error error={error}")
                    for existing in list(workers.values()):
                        stop_worker(existing)
                    raise error
                if kind == "stage2_target_result" and slot is not None:
                    index = int(message.get("index", 0) or 0)
                    if index in records_by_index:
                        continue
                    if slot.current_row is None or slot.current_index != index:
                        continue
                    job = job_by_index[index]
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    record = finalize_target_result(job, message)
                    records_by_index[index] = record
                    progress.update(record=record)
                    assign_pending(slot)

            for worker_id, slot in list(workers.items()):
                if slot.current_row is None and not slot.process.is_alive() and pending_jobs:
                    respawn_worker(worker_id)
                    continue
                if slot.current_row is None:
                    continue
                elapsed = time.monotonic() - slot.started_at
                current_job = job_by_index[slot.current_index]
                persisted_result = _load_stage2_result_message_from_file(config=config, job=current_job)
                if persisted_result is not None:
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    record = finalize_target_result(current_job, persisted_result)
                    records_by_index[current_job.index] = record
                    progress.update(record=record)
                    assign_pending(slot)
                    continue
                if elapsed >= float(config.benchmark_runtime.max_row_seconds):
                    record = record_timeout(current_job, elapsed)
                    records_by_index[current_job.index] = record
                    progress.update(record=record)
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    respawn_worker(worker_id)
                    continue
                if not slot.process.is_alive():
                    error = RuntimeError("Worker process exited unexpectedly during stage2 target execution.")
                    _write_stage2_error_file(config=config, job=current_job, error=error, retryable=True)
                    record = _stage2_summary_record(
                        job=current_job,
                        is_error=True,
                        output_dir=str(_case_output_dir(config=config, row=current_job.row)),
                        error=f"{type(error).__name__}: {error}",
                        retryable=True,
                    )
                    emit_target_error(
                        f"[benchmark] stage2 error testcase_id={current_job.row.testcase_id} "
                        f"row_id={current_job.row.row_id} target_id={current_job.target_id} error={record['error']}"
                    )
                    records_by_index[current_job.index] = record
                    progress.update(record=record)
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    respawn_worker(worker_id)
    finally:
        progress.close()
        for slot in list(workers.values()):
            stop_worker(slot)

    records = [records_by_index[index] for index in sorted(records_by_index)]
    payload = {
        "config": config.__dict__,
        "stage": "stage2",
        "summary": summarize_stage2(records),
        "records": records,
    }
    write_json(Path(config.output_dir) / "stage2_summary.json", payload)
    return payload


def _run_aggregate_benchmark(config: BenchmarkRunConfig) -> dict[str, Any]:
    rows = load_aligned_benchmark_rows(
        jsonl_path=config.jsonl_path,
        scene_graph_dir=config.scene_graph_dir,
        limit_cases=config.limit_cases,
        max_rows=config.max_rows,
    )
    console = VerboseConsole(config.verbose)
    progress = BenchmarkProgressTracker(total=len(rows), enabled=config.show_progress, show_accuracy=True)
    records_by_index: dict[int, dict[str, Any]] = {}
    pending_jobs: deque[tuple[int, BenchmarkRow]] = deque()
    annotations_by_image = _load_annotations_by_image(
        config.jsonl_path,
        config.annotations_jsonl,
    )
    for index, row in enumerate(rows, start=1):
        case_output_dir = _case_output_dir(config=config, row=row)
        record_path = _case_record_path(config=config, row=row)
        if config.resume:
            resumed_record = _load_existing_success_record(
                config=config,
                row=row,
                case_output_dir=case_output_dir,
                record_path=record_path,
                annotations_by_image=annotations_by_image,
            )
            if resumed_record is not None:
                records_by_index[index] = resumed_record
                continue
        pending_jobs.append((index, row))

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    worker_count = min(max(1, int(config.max_workers)), len(pending_jobs)) if pending_jobs else 0
    workers: dict[int, _WorkerSlot] = {}

    def emit_row_error(message: str) -> None:
        progress.log_event(message)

    def spawn_worker(worker_id: int) -> _WorkerSlot:
        task_queue = ctx.Queue(maxsize=1)
        worker_config = _config_for_worker(config, None)
        process = ctx.Process(
            target=_benchmark_worker_loop,
            kwargs={
                "worker_id": worker_id,
                "config": worker_config,
                "task_queue": task_queue,
                "result_queue": result_queue,
            },
        )
        process.start()
        slot = _WorkerSlot(
            worker_id=worker_id,
            process=process,
            task_queue=task_queue,
            assigned_gpu_id=None,
        )
        workers[worker_id] = slot
        console.emit("[benchmark] spawn aggregate worker_id=%s assigned_gpu=none" % worker_id)
        return slot

    def stop_worker(slot: _WorkerSlot) -> None:
        try:
            if slot.process.is_alive():
                slot.task_queue.put_nowait(None)
                slot.process.join(timeout=float(config.benchmark_runtime.kill_grace_seconds))
        except Exception:
            pass
        if slot.process.is_alive() and slot.task_queue is None:
            slot.process.join(timeout=float(config.benchmark_runtime.kill_grace_seconds))
        if slot.process.is_alive():
            slot.process.terminate()
            slot.process.join(timeout=float(config.benchmark_runtime.kill_grace_seconds))
        if slot.process.is_alive():
            slot.process.kill()
            slot.process.join(timeout=1.0)

    def respawn_worker(worker_id: int) -> _WorkerSlot:
        previous = workers.pop(worker_id, None)
        if previous is not None:
            stop_worker(previous)
        return spawn_worker(worker_id)

    def assign_pending(slot: _WorkerSlot) -> None:
        if not slot.ready or slot.current_row is not None or not pending_jobs:
            return
        index, row = pending_jobs.popleft()
        slot.current_index = index
        slot.current_row = row
        slot.started_at = time.monotonic()
        scene_graph_path = str(Path(config.scene_graph_dir) / f"{row.testcase_id}.json")
        slot.task_queue.put(
            {
                "stage": "aggregate",
                "index": index,
                "row": row,
                "scene_graph_path": scene_graph_path,
            }
        )

    def finalize_row_result(index: int, row: BenchmarkRow, child_result: dict[str, Any]) -> dict[str, Any]:
        case_output_dir = _case_output_dir(config=config, row=row)
        record_path = _case_record_path(config=config, row=row)
        report = _load_final_report(case_output_dir)
        if child_result.get("ok", False) and report is not None:
            record = build_record_from_report(
                row=row,
                report=report,
                output_dir=str(case_output_dir),
                score_threshold=config.score_threshold,
                annotations_by_image=annotations_by_image,
            )
            write_json(record_path, {"record": record, "report": report})
            return record

        error_text = str(child_result.get("error", "")).strip()
        if not error_text:
            error_text = "RuntimeError: Worker finished without producing final_report.json."
        partial_artifacts = _load_partial_artifacts(case_output_dir)
        record = build_error_record(
            row=row,
            error=RuntimeError(error_text),
            output_dir=str(case_output_dir),
            annotations_by_image=annotations_by_image,
            extra={"partial_artifacts": partial_artifacts},
        )
        write_json(record_path, {"record": record, "error": record["error"], "partial_artifacts": partial_artifacts})
        emit_row_error(
            f"[benchmark] aggregate error testcase_id={row.testcase_id} row_id={row.row_id} "
            f"benchmark_model={row.model} error={record['error']}"
        )
        return record

    def record_timeout(slot: _WorkerSlot) -> dict[str, Any]:
        assert slot.current_row is not None
        row = slot.current_row
        case_output_dir = _case_output_dir(config=config, row=row)
        record_path = _case_record_path(config=config, row=row)
        error = RuntimeError(
            "Row exceeded "
            f"max_row_seconds={config.benchmark_runtime.max_row_seconds} "
            "during aggregate and the worker subprocess was terminated."
        )
        partial_artifacts = _load_partial_artifacts(case_output_dir)
        record = build_error_record(
            row=row,
            error=error,
            output_dir=str(case_output_dir),
            annotations_by_image=annotations_by_image,
            extra={"partial_artifacts": partial_artifacts},
        )
        write_json(record_path, {"record": record, "error": record["error"], "partial_artifacts": partial_artifacts})
        emit_row_error(
            f"[benchmark] aggregate timeout testcase_id={row.testcase_id} row_id={row.row_id} "
            f"after={time.monotonic() - slot.started_at:.3f}s error={record['error']}"
        )
        return record

    progress.start()
    try:
        for record in [records_by_index[index] for index in sorted(records_by_index)]:
            progress.update(record=record)
        for worker_id in range(1, worker_count + 1):
            spawn_worker(worker_id)

        while len(records_by_index) < len(rows):
            for slot in list(workers.values()):
                if slot.ready:
                    assign_pending(slot)

            try:
                message = result_queue.get(timeout=0.5)
            except queue.Empty:
                message = None

            if message is not None:
                kind = str(message.get("kind", ""))
                worker_id = int(message.get("worker_id"))
                slot = workers.get(worker_id)
                if kind == "worker_ready":
                    if slot is not None:
                        slot.ready = True
                        assign_pending(slot)
                    continue
                if kind == "worker_init_error":
                    error = RuntimeError(str(message.get("error", "Worker initialization failed.")))
                    emit_row_error(f"[benchmark] fatal worker_init_error error={error}")
                    for existing in list(workers.values()):
                        stop_worker(existing)
                    raise error
                if kind == "aggregate_result" and slot is not None and slot.current_row is not None:
                    index = slot.current_index
                    row = slot.current_row
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    record = finalize_row_result(index, row, message)
                    records_by_index[index] = record
                    progress.update(record=record)
                    assign_pending(slot)

            for worker_id, slot in list(workers.items()):
                if slot.current_row is None and not slot.process.is_alive() and pending_jobs:
                    respawn_worker(worker_id)
                    continue
                if slot.current_row is None:
                    continue
                elapsed = time.monotonic() - slot.started_at
                if elapsed >= float(config.benchmark_runtime.max_row_seconds):
                    record = record_timeout(slot)
                    records_by_index[slot.current_index] = record
                    progress.update(record=record)
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    respawn_worker(worker_id)
                    continue
                if not slot.process.is_alive():
                    row = slot.current_row
                    index = slot.current_index
                    case_output_dir = _case_output_dir(config=config, row=row)
                    partial_artifacts = _load_partial_artifacts(case_output_dir)
                    error_record = build_error_record(
                        row=row,
                        error=RuntimeError("Worker process exited unexpectedly during aggregate execution."),
                        output_dir=str(case_output_dir),
                        annotations_by_image=annotations_by_image,
                        extra={"partial_artifacts": partial_artifacts},
                    )
                    write_json(
                        _case_record_path(config=config, row=row),
                        {"record": error_record, "error": error_record["error"], "partial_artifacts": partial_artifacts},
                    )
                    emit_row_error(
                        f"[benchmark] aggregate error testcase_id={row.testcase_id} row_id={row.row_id} "
                        f"benchmark_model={row.model} error={error_record['error']}"
                    )
                    records_by_index[index] = error_record
                    progress.update(record=error_record)
                    slot.current_index = None
                    slot.current_row = None
                    slot.started_at = 0.0
                    respawn_worker(worker_id)
    finally:
        progress.close()
        for slot in list(workers.values()):
            stop_worker(slot)

    records = [records_by_index[index] for index in sorted(records_by_index)]
    summary = summarize(records)
    payload = {
        "config": config.__dict__,
        "stage": "aggregate",
        "summary": summary,
        "records": records,
    }
    write_json(Path(config.output_dir) / "summary.json", payload)
    return payload


def _extract_textual_variant_fields(
    textual_adjudication: dict[str, Any] | None,
    *,
    variant: str,
) -> dict[str, Any]:
    details = textual_adjudication.get(variant) if isinstance(textual_adjudication, dict) else None
    if not isinstance(details, dict):
        details = {}
    rating = _normalize_ordinal_rating(details.get("rating"), explicit_rating=True)
    if rating is None:
        rating = _normalize_ordinal_rating(details.get("label"), explicit_rating=True)
    label = _normalize_ordinal_label(details.get("label"), explicit_rating=True)
    if label is None:
        label = _normalize_ordinal_label(rating, explicit_rating=True)
    confidence_value = details.get("confidence")
    confidence = float(confidence_value) if isinstance(confidence_value, (int, float)) else None
    verification_uncertainties = list(details.get("verification_uncertainties") or []) if isinstance(details.get("verification_uncertainties"), list) else []
    prompt_internal_errors = list(details.get("prompt_internal_errors") or []) if isinstance(details.get("prompt_internal_errors"), list) else []
    prompt_external_errors = list(details.get("prompt_external_errors") or []) if isinstance(details.get("prompt_external_errors"), list) else []
    return {
        "rating": rating,
        "label": label,
        "confidence": confidence,
        "verification_uncertainties": verification_uncertainties,
        "prompt_internal_errors": prompt_internal_errors,
        "prompt_external_errors": prompt_external_errors,
    }


def build_record_from_report(
    *,
    row: BenchmarkRow,
    report: dict[str, Any],
    output_dir: str,
    score_threshold: float,
    annotations_by_image: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    pred_score = predicted_score_from_report(report, score_threshold)
    textual_adjudication = report.get("textual_adjudication") if isinstance(report, dict) else None
    strict_fields = _extract_textual_variant_fields(textual_adjudication, variant="strict")
    human_fields = _extract_textual_variant_fields(textual_adjudication, variant="human")
    aggregate_rating = _normalize_ordinal_rating(report.get("aggregate_rating"), explicit_rating=True)
    if aggregate_rating is None:
        aggregate_rating = _normalize_ordinal_rating(((report.get("scores") or {}).get("aggregate_suggested_rating")), explicit_rating=True)
    aggregate_label = _normalize_ordinal_label(report.get("aggregate_label"), explicit_rating=True)
    if aggregate_label is None:
        aggregate_label = _normalize_ordinal_label(((report.get("scores") or {}).get("aggregate_suggested_label")), explicit_rating=True)
    if aggregate_label is None and aggregate_rating is not None:
        aggregate_label = _normalize_ordinal_label(aggregate_rating, explicit_rating=True)
    gt_score = _annotation_gt_score(row, annotations_by_image)
    gt_fields = _ground_truth_ordinal_fields(gt_score=gt_score)
    strict_ordinal_fields = _prediction_ordinal_fields_for_record(
        gt_score=gt_score,
        textual_label=strict_fields["rating"],
        is_error=False,
        variant="strict",
    )
    human_ordinal_fields = _prediction_ordinal_fields_for_record(
        gt_score=gt_score,
        textual_label=human_fields["rating"],
        is_error=False,
        variant="human",
    )
    aggregate_ordinal_fields = _prediction_ordinal_fields_for_record(
        gt_score=gt_score,
        textual_label=aggregate_rating,
        is_error=False,
        variant="aggregate",
    )
    return {
        "row_id": row.row_id,
        "testcase_id": row.testcase_id,
        "model": row.model,
        "img_path": row.image_path,
        "gt_score": gt_score,
        "pred_score": pred_score,
        "final_score": float(report["final_score"]),
        "summary_verdict": report["summary_verdict"],
        "aggregate_rating": aggregate_rating,
        "aggregate_label": aggregate_label,
        "textual_adjudication_strict_rating": strict_fields["rating"],
        "textual_adjudication_strict_label": strict_fields["label"],
        "textual_adjudication_human_rating": human_fields["rating"],
        "textual_adjudication_human_label": human_fields["label"],
        "textual_adjudication_strict_confidence": strict_fields["confidence"],
        "textual_adjudication_human_confidence": human_fields["confidence"],
        "textual_adjudication_strict_verification_uncertainties": strict_fields["verification_uncertainties"],
        "textual_adjudication_human_verification_uncertainties": human_fields["verification_uncertainties"],
        "textual_adjudication_strict_prompt_internal_errors": strict_fields["prompt_internal_errors"],
        "textual_adjudication_human_prompt_internal_errors": human_fields["prompt_internal_errors"],
        "textual_adjudication_strict_prompt_external_errors": strict_fields["prompt_external_errors"],
        "textual_adjudication_human_prompt_external_errors": human_fields["prompt_external_errors"],
        **gt_fields,
        **strict_ordinal_fields,
        **human_ordinal_fields,
        **aggregate_ordinal_fields,
        "output_dir": output_dir,
        "is_error": False,
    }


def build_error_record(
    *,
    row: BenchmarkRow,
    error: Exception,
    output_dir: str = "",
    annotations_by_image: dict[str, dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    gt_score = _annotation_gt_score(row, annotations_by_image)
    gt_fields = _ground_truth_ordinal_fields(gt_score=gt_score)
    strict_ordinal_fields = _prediction_ordinal_fields_for_record(
        gt_score=gt_score,
        textual_label=None,
        is_error=True,
        variant="strict",
    )
    human_ordinal_fields = _prediction_ordinal_fields_for_record(
        gt_score=gt_score,
        textual_label=None,
        is_error=True,
        variant="human",
    )
    aggregate_ordinal_fields = _prediction_ordinal_fields_for_record(
        gt_score=gt_score,
        textual_label=None,
        is_error=True,
        variant="aggregate",
    )
    record = {
        "row_id": row.row_id,
        "testcase_id": row.testcase_id,
        "model": row.model,
        "img_path": row.image_path,
        "gt_score": gt_score,
        "pred_score": None,
        "final_score": 0.0,
        "summary_verdict": "error",
        "aggregate_rating": None,
        "aggregate_label": None,
        "textual_adjudication_strict_rating": None,
        "textual_adjudication_strict_label": None,
        "textual_adjudication_human_rating": None,
        "textual_adjudication_human_label": None,
        "textual_adjudication_strict_confidence": None,
        "textual_adjudication_human_confidence": None,
        "textual_adjudication_strict_verification_uncertainties": [],
        "textual_adjudication_human_verification_uncertainties": [],
        "textual_adjudication_strict_prompt_internal_errors": [],
        "textual_adjudication_human_prompt_internal_errors": [],
        "textual_adjudication_strict_prompt_external_errors": [],
        "textual_adjudication_human_prompt_external_errors": [],
        "output_dir": output_dir,
        "error": _format_error_value(error),
        **gt_fields,
        **strict_ordinal_fields,
        **human_ordinal_fields,
        **aggregate_ordinal_fields,
        "is_error": True,
    }
    if extra:
        record.update(extra)
    return record
