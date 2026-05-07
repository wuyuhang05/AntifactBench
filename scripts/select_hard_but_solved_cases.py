from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


BAD_LABELS = {"CLEAR_DEVIATION", "MISSING_OR_OPPOSITE"}
EXACT_LABEL = "EXACT"

PRESET_THRESHOLDS: dict[str, dict[str, float]] = {
    "strict": {
        "mean_max": 0.65,
        "median_max": 0.62,
        "bad_fraction_min": 0.50,
        "prior_score_max": 0.60,
        "high_score_min": 0.90,
    },
    "relaxed_a": {
        "mean_max": 0.72,
        "median_max": 0.70,
        "bad_fraction_min": 0.375,
        "prior_score_max": 0.65,
        "high_score_min": 0.86,
    },
    "relaxed_b": {
        "mean_max": 0.78,
        "median_max": 0.76,
        "bad_fraction_min": 0.25,
        "prior_score_max": 0.70,
        "high_score_min": 0.84,
    },
    "broad_c": {
        "mean_max": 0.84,
        "median_max": 0.82,
        "bad_fraction_min": 0.25,
        "prior_score_max": 0.75,
        "high_score_min": 0.82,
    },
    "very_broad_d": {
        "mean_max": 0.90,
        "median_max": 0.88,
        "bad_fraction_min": 0.125,
        "prior_score_max": 0.80,
        "high_score_min": 0.80,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select prompt cases that are globally hard across rollout variants "
            "but have at least one solved/high-quality variant."
        )
    )
    parser.add_argument(
        "--summary-json",
        default="outputs/feedback_guided_badcase_pipeline_fullgen_20260422/eval/summary.json",
    )
    parser.add_argument(
        "--benchmark-jsonl",
        default="outputs/feedback_guided_badcase_pipeline_fullgen_20260422/benchmark/T2I_eval_generated.jsonl",
    )
    parser.add_argument(
        "--baseline-enriched-jsonl",
        default="outputs/autoeval_gpt_image_1p5_eval/runs_full_all_20260421/summary_enriched_cases.jsonl",
        help="Optional upstream baseline eval file used only for hit-rate estimates.",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESET_THRESHOLDS),
        default="relaxed_b",
        help="Threshold preset. relaxed_b is the recommended broader-but-still-useful setting.",
    )
    parser.add_argument("--mean-max", type=float, default=None)
    parser.add_argument("--median-max", type=float, default=None)
    parser.add_argument("--bad-fraction-min", type=float, default=None)
    parser.add_argument("--prior-score-max", type=float, default=None)
    parser.add_argument("--high-score-min", type=float, default=None)
    parser.add_argument("--target-count", type=int, default=300)
    parser.add_argument("--output-prefix", default=None)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def label(value: Any) -> str:
    return str(value or "").strip().upper()


def load_benchmark_metadata(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for row in iter_jsonl(path):
        testcase_id = str(row.get("testcase_id") or "")
        row_id = safe_int(row.get("id"))
        out[(testcase_id, row_id)] = row
    return out


def variant_kind(record: dict[str, Any], benchmark_row: dict[str, Any]) -> str:
    strategy = str(benchmark_row.get("rollout_strategy") or "").strip()
    if strategy:
        return strategy
    name = os.path.basename(str(record.get("img_path") or benchmark_row.get("img_path") or ""))
    if "__micro_" in name:
        return "micro_prompt"
    if "__exact_" in name:
        return "exact_repeat"
    return "unknown"


def any_exact(record: dict[str, Any]) -> bool:
    return (
        label(record.get("aggregate_label")) == EXACT_LABEL
        or label(record.get("textual_adjudication_human_label")) == EXACT_LABEL
        or label(record.get("textual_adjudication_strict_label")) == EXACT_LABEL
    )


def exact_consensus(record: dict[str, Any]) -> bool:
    return (
        label(record.get("textual_adjudication_human_label")) == EXACT_LABEL
        and label(record.get("textual_adjudication_strict_label")) == EXACT_LABEL
    )


def is_solved(record: dict[str, Any], *, high_score_min: float) -> bool:
    if record.get("is_error"):
        return False
    score = safe_float(record.get("final_score")) or 0.0
    return (score >= high_score_min and any_exact(record)) or exact_consensus(record)


def row_prompt(benchmark_rows: list[dict[str, Any]]) -> str:
    for row in benchmark_rows:
        for key in ("base_prompt", "caption", "generation_prompt"):
            value = str(row.get(key) or "").strip()
            if value:
                return value
    return ""


def build_case_rows(
    *,
    summary_payload: dict[str, Any],
    benchmark_by_key: dict[tuple[str, int], dict[str, Any]],
    thresholds: dict[str, float],
) -> list[dict[str, Any]]:
    grouped_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in summary_payload.get("records", []):
        testcase_id = str(record.get("testcase_id") or "")
        if testcase_id:
            grouped_records[testcase_id].append(record)

    rows: list[dict[str, Any]] = []
    for testcase_id, records in sorted(grouped_records.items()):
        valid = [record for record in records if not record.get("is_error")]
        scores = [safe_float(record.get("final_score")) for record in valid]
        scores = [score for score in scores if score is not None]
        if not scores:
            continue

        benchmark_rows = [
            benchmark_by_key.get((testcase_id, safe_int(record.get("row_id"))), {})
            for record in records
        ]
        prior_label = label(next((row.get("prior_eval_label") for row in benchmark_rows if row.get("prior_eval_label")), ""))
        prior_score = next(
            (
                safe_float(row.get("prior_eval_score"))
                for row in benchmark_rows
                if safe_float(row.get("prior_eval_score")) is not None
            ),
            None,
        )
        if prior_label not in BAD_LABELS:
            continue
        if prior_score is not None and prior_score > thresholds["prior_score_max"]:
            continue

        human_labels = [label(record.get("textual_adjudication_human_label")) for record in valid]
        bad_count = sum(item in BAD_LABELS for item in human_labels)
        bad_fraction = bad_count / len(valid)
        mean_score = statistics.mean(scores)
        median_score = statistics.median(scores)
        if mean_score > thresholds["mean_max"]:
            continue
        if median_score > thresholds["median_max"]:
            continue
        if bad_fraction < thresholds["bad_fraction_min"]:
            continue

        solved_records = [record for record in valid if is_solved(record, high_score_min=thresholds["high_score_min"])]
        if not solved_records:
            continue
        best_record = max(solved_records, key=lambda record: safe_float(record.get("final_score")) or 0.0)
        best_benchmark = benchmark_by_key.get((testcase_id, safe_int(best_record.get("row_id"))), {})

        aggregate_counts = Counter(label(record.get("aggregate_label")) for record in valid if label(record.get("aggregate_label")))
        human_counts = Counter(label(record.get("textual_adjudication_human_label")) for record in valid if label(record.get("textual_adjudication_human_label")))
        strict_counts = Counter(label(record.get("textual_adjudication_strict_label")) for record in valid if label(record.get("textual_adjudication_strict_label")))
        exact_count_any = sum(1 for record in valid if any_exact(record))
        exact_count_consensus = sum(1 for record in valid if exact_consensus(record))
        variant_counts = Counter(
            variant_kind(record, benchmark_by_key.get((testcase_id, safe_int(record.get("row_id"))), {}))
            for record in valid
        )

        rows.append(
            {
                "testcase_id": testcase_id,
                "variant_count": len(records),
                "valid_variant_count": len(valid),
                "solved_variant_count": len(solved_records),
                "bad_human_count": bad_count,
                "bad_human_fraction": round(bad_fraction, 4),
                "mean_score": round(mean_score, 4),
                "median_score": round(median_score, 4),
                "min_score": round(min(scores), 4),
                "max_score": round(max(scores), 4),
                "score_std": round(statistics.pstdev(scores) if len(scores) > 1 else 0.0, 4),
                "prior_eval_label": prior_label,
                "prior_eval_score": round(prior_score, 4) if prior_score is not None else None,
                "best_row_id": safe_int(best_record.get("row_id")),
                "best_generation_id": best_benchmark.get("generation_id") or "",
                "best_variant_kind": variant_kind(best_record, best_benchmark),
                "best_prompt_variant_type": best_benchmark.get("prompt_variant_type") or "",
                "best_score": round(safe_float(best_record.get("final_score")) or 0.0, 4),
                "best_aggregate_label": label(best_record.get("aggregate_label")),
                "best_human_label": label(best_record.get("textual_adjudication_human_label")),
                "best_strict_label": label(best_record.get("textual_adjudication_strict_label")),
                "exact_count_any": exact_count_any,
                "exact_count_consensus": exact_count_consensus,
                "exact_repeat_count": variant_counts.get("exact_repeat", 0),
                "micro_prompt_count": variant_counts.get("micro_prompt", 0),
                "aggregate_label_counts": dict(aggregate_counts),
                "human_label_counts": dict(human_counts),
                "strict_label_counts": dict(strict_counts),
                "best_img_path": best_record.get("img_path") or best_benchmark.get("source_image_path") or "",
                "prompt": row_prompt(benchmark_rows),
            }
        )

    rows.sort(key=lambda row: (row["mean_score"], -row["best_score"], row["solved_variant_count"], row["testcase_id"]))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "testcase_id",
        "variant_count",
        "valid_variant_count",
        "solved_variant_count",
        "bad_human_count",
        "bad_human_fraction",
        "mean_score",
        "median_score",
        "min_score",
        "max_score",
        "score_std",
        "prior_eval_label",
        "prior_eval_score",
        "best_row_id",
        "best_generation_id",
        "best_variant_kind",
        "best_prompt_variant_type",
        "best_score",
        "best_aggregate_label",
        "best_human_label",
        "best_strict_label",
        "exact_count_any",
        "exact_count_consensus",
        "exact_repeat_count",
        "micro_prompt_count",
        "best_img_path",
        "prompt",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def count_unique_testcases_jsonl(path: Path | None, key: str) -> int | None:
    if path is None or not path.exists():
        return None
    values = set()
    for row in iter_jsonl(path):
        value = str(row.get(key) or "").strip()
        if value:
            values.add(value)
    return len(values)


def main() -> None:
    args = parse_args()
    thresholds = dict(PRESET_THRESHOLDS[args.preset])
    for arg_name, threshold_name in (
        ("mean_max", "mean_max"),
        ("median_max", "median_max"),
        ("bad_fraction_min", "bad_fraction_min"),
        ("prior_score_max", "prior_score_max"),
        ("high_score_min", "high_score_min"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            thresholds[threshold_name] = value

    summary_path = Path(args.summary_json).resolve()
    benchmark_path = Path(args.benchmark_jsonl).resolve()
    baseline_enriched_path = Path(args.baseline_enriched_jsonl).resolve() if args.baseline_enriched_jsonl else None
    if args.output_prefix:
        prefix = Path(args.output_prefix).resolve()
    else:
        prefix = summary_path.with_name(f"{summary_path.stem}_hard_but_solved_{args.preset}")

    summary_payload = read_json(summary_path)
    benchmark_by_key = load_benchmark_metadata(benchmark_path)
    rows = build_case_rows(
        summary_payload=summary_payload,
        benchmark_by_key=benchmark_by_key,
        thresholds=thresholds,
    )

    jsonl_path = prefix.with_name(prefix.name + "_cases.jsonl")
    csv_path = prefix.with_name(prefix.name + "_cases.csv")
    report_path = prefix.with_name(prefix.name + "_report.json")
    write_jsonl(jsonl_path, rows)
    write_csv(csv_path, rows)

    selected_testcase_count = len({str(row.get("testcase_id") or "") for row in benchmark_by_key.values() if row.get("testcase_id")})
    source_testcase_count = count_unique_testcases_jsonl(baseline_enriched_path, "testcase_id")
    candidate_count = len(rows)
    selected_hit_rate = candidate_count / selected_testcase_count if selected_testcase_count else None
    source_hit_rate = candidate_count / source_testcase_count if source_testcase_count else None
    estimated_selected_needed = math.ceil(args.target_count / selected_hit_rate) if selected_hit_rate else None
    estimated_source_needed = math.ceil(args.target_count / source_hit_rate) if source_hit_rate else None

    report = {
        "preset": args.preset,
        "thresholds": thresholds,
        "summary_json": str(summary_path),
        "benchmark_jsonl": str(benchmark_path),
        "baseline_enriched_jsonl": str(baseline_enriched_path) if baseline_enriched_path else None,
        "candidate_count": candidate_count,
        "target_count": args.target_count,
        "selected_testcase_count": selected_testcase_count,
        "selected_hit_rate": round(selected_hit_rate, 6) if selected_hit_rate is not None else None,
        "source_testcase_count": source_testcase_count,
        "source_hit_rate": round(source_hit_rate, 6) if source_hit_rate is not None else None,
        "estimated_selected_testcases_needed_for_target": estimated_selected_needed,
        "estimated_source_testcases_needed_for_target": estimated_source_needed,
        "estimated_additional_selected_testcases_needed": (
            max(0, estimated_selected_needed - selected_testcase_count)
            if estimated_selected_needed is not None
            else None
        ),
        "estimated_additional_source_testcases_needed": (
            max(0, estimated_source_needed - source_testcase_count)
            if estimated_source_needed is not None and source_testcase_count is not None
            else None
        ),
        "jsonl": str(jsonl_path),
        "csv": str(csv_path),
        "top10": rows[:10],
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
