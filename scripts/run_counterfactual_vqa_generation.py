from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from autoeval.common.json_utils import write_json
from autoeval.data.benchmark_loader import BenchmarkRow, load_aligned_benchmark_rows
from autoeval.data.scene_graph_loader import load_scene_graph
from autoeval.llm.gpt_client import GPTClientConfig, RepoGPTClient, validate_model_version_key
from autoeval.vqa.counterfactual_generator import CounterfactualVQAGenerator


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL = str(ARTIFACT_ROOT / "examples" / "smoke_eval" / "benchmark.jsonl")
DEFAULT_SCENE_GRAPH_DIR = str(ARTIFACT_ROOT / "examples" / "smoke_eval" / "scene_graphs")


@dataclass
class CounterfactualVQARunConfig:
    jsonl_path: str
    scene_graph_dir: str
    output_jsonl: str
    max_questions_per_row: int = 3
    model_version: str = "gpt5.2"
    credential_name: str = "default"
    max_workers: int = 1
    limit_cases: int | None = None
    max_rows: int | None = None
    max_output_tokens: int = 8000
    show_progress: bool = True
    gt_only: bool = False
    counterfactual_focal_only: bool = False
    require_graph_refs: bool = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a text-grounded counterfactual VQA JSONL from benchmark rows and scene graphs."
    )
    parser.add_argument("--jsonl", default=DEFAULT_JSONL)
    parser.add_argument("--scene-graph-dir", default=DEFAULT_SCENE_GRAPH_DIR)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument(
        "--max-questions-per-row",
        type=int,
        default=3,
        help="Maximum kept VQA items per benchmark row. Values above 3 are clamped to 3.",
    )
    parser.add_argument("--model-version", default="gpt5.2", help="MODEL_VERSIONS key for generation and validation.")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--debug",
        type=int,
        default=None,
        help="Debug mode: only process the first N aligned benchmark rows. Overrides --max-rows.",
    )
    parser.add_argument("--max-output-tokens", type=int, default=8000)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument(
        "--gt-only",
        action="store_true",
        help="Generate only for rows whose img_path is a gt image, giving one row per (gt_image, prompt) pair.",
    )
    parser.add_argument(
        "--counterfactual-focal-only",
        action="store_true",
        help="Keep only items validated/tagged as counterfactual_focal.",
    )
    parser.add_argument(
        "--require-graph-refs",
        action="store_true",
        help="Drop generated items that do not include graph_refs.",
    )
    return parser


def run_counterfactual_vqa_generation(config: CounterfactualVQARunConfig) -> dict[str, Any]:
    if config.max_questions_per_row < 1:
        raise ValueError("--max-questions-per-row must be positive.")
    if config.max_workers < 1:
        raise ValueError("--max-workers must be positive.")

    probe_client = RepoGPTClient(
        GPTClientConfig(
            model_version=config.model_version,
            credential_name=config.credential_name,
            max_output_tokens=config.max_output_tokens,
        )
    )
    if not probe_client.available():
        raise RuntimeError("Counterfactual VQA generation requires BASE_URL and API_KEY.")

    rows = load_aligned_benchmark_rows(
        jsonl_path=config.jsonl_path,
        scene_graph_dir=config.scene_graph_dir,
        limit_cases=config.limit_cases,
        max_rows=None if config.gt_only else config.max_rows,
    )
    if config.gt_only:
        rows = [row for row in rows if _is_gt_image_row(row)]
        if config.max_rows is not None:
            rows = rows[: int(config.max_rows)]
    records_by_index: dict[int, dict[str, Any]] = {}
    worker_count = min(max(1, int(config.max_workers)), len(rows)) if rows else 0
    completed = 0

    if worker_count > 0:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(_generate_row_items, config=config, row=row, index=index): index
                for index, row in enumerate(rows, start=1)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    records_by_index[index] = future.result()
                except Exception as exc:
                    row = rows[index - 1]
                    records_by_index[index] = _row_error_record(config=config, index=index, row=row, error=exc)
                    _emit_progress(
                        config,
                        f"[counterfactual-vqa] error testcase_id={row.testcase_id} "
                        f"row_id={row.row_id} error={type(exc).__name__}: {exc}",
                    )
                completed += 1
                if completed == len(rows) or completed % 5 == 0:
                    _emit_progress(config, f"[counterfactual-vqa] progress {completed}/{len(rows)}")

    records = [records_by_index[index] for index in sorted(records_by_index)]
    items = [item for record in records for item in record.get("items", []) if not record.get("is_error")]
    output_path = Path(config.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=True) + "\n")

    summary = _summarize(records=records, items=items, config=config)
    summary_path = output_path.with_suffix(".summary.json")
    write_json(summary_path, {"config": asdict(config), "summary": summary, "records": records})
    return {
        "output_jsonl": str(output_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def _generate_row_items(*, config: CounterfactualVQARunConfig, row: BenchmarkRow, index: int) -> dict[str, Any]:
    scene_graph_path = Path(config.scene_graph_dir) / f"{row.testcase_id}.json"
    scene_graph = load_scene_graph(scene_graph_path)
    client = RepoGPTClient(
        GPTClientConfig(
            model_version=config.model_version,
            credential_name=config.credential_name,
            max_output_tokens=config.max_output_tokens,
        )
    )
    generator = CounterfactualVQAGenerator(
        client,
        max_questions_per_row=config.max_questions_per_row,
        validate_items=True,
        max_output_tokens=config.max_output_tokens,
    )
    items = generator.generate_for_row(row=row, scene_graph=scene_graph)
    items = _filter_generated_items(
        items,
        counterfactual_focal_only=config.counterfactual_focal_only,
        require_graph_refs=config.require_graph_refs,
    )
    for item in items:
        if config.gt_only:
            item["source_pair_id"] = f"{row.testcase_id}__gt"
            item["source_image_role"] = "gt_image"
            item["prompt"] = row.caption
    return {
        "index": index,
        "source_row_id": row.row_id,
        "testcase_id": row.testcase_id,
        "image_path": row.image_path,
        "scene_graph_path": str(scene_graph_path),
        "question_count": len(items),
        "is_error": False,
        "items": items,
    }


def _row_error_record(
    *,
    config: CounterfactualVQARunConfig,
    index: int,
    row: BenchmarkRow,
    error: Exception,
) -> dict[str, Any]:
    scene_graph_path = Path(config.scene_graph_dir) / f"{row.testcase_id}.json"
    return {
        "index": index,
        "source_row_id": row.row_id,
        "testcase_id": row.testcase_id,
        "image_path": row.image_path,
        "scene_graph_path": str(scene_graph_path),
        "question_count": 0,
        "is_error": True,
        "error": f"{type(error).__name__}: {error}",
        "items": [],
    }


def _is_gt_image_row(row: BenchmarkRow) -> bool:
    img_path = str(row.img_path or row.image_path)
    return "_gt." in img_path or img_path.endswith("_gt.png")


def _filter_generated_items(
    items: list[dict[str, Any]],
    *,
    counterfactual_focal_only: bool,
    require_graph_refs: bool,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for item in items:
        flags = {str(flag) for flag in item.get("quality_flags", [])}
        if counterfactual_focal_only and "counterfactual_focal" not in flags:
            continue
        if require_graph_refs and not item.get("graph_refs"):
            continue
        filtered.append(item)
    return filtered


def _summarize(
    *,
    records: list[dict[str, Any]],
    items: list[dict[str, Any]],
    config: CounterfactualVQARunConfig,
) -> dict[str, Any]:
    answer_type_counts = Counter(str(item.get("answer_type", "")) for item in items)
    quality_flag_counts: Counter[str] = Counter()
    for item in items:
        for flag in item.get("quality_flags", []):
            quality_flag_counts[str(flag)] += 1

    valid_records = [record for record in records if not record.get("is_error")]
    error_records = [record for record in records if record.get("is_error")]
    return {
        "row_total": len(records),
        "valid_row_total": len(valid_records),
        "error_total": len(error_records),
        "question_total": len(items),
        "max_questions_per_row": min(int(config.max_questions_per_row), 3),
        "gt_only": bool(config.gt_only),
        "counterfactual_focal_only": bool(config.counterfactual_focal_only),
        "require_graph_refs": bool(config.require_graph_refs),
        "mean_questions_per_valid_row": (len(items) / len(valid_records)) if valid_records else 0.0,
        "answer_type_counts": dict(sorted(answer_type_counts.items())),
        "quality_flag_counts": dict(sorted(quality_flag_counts.items())),
        "errors": [
            {
                "source_row_id": record.get("source_row_id"),
                "testcase_id": record.get("testcase_id"),
                "error": record.get("error"),
            }
            for record in error_records
        ],
    }


def _emit_progress(config: CounterfactualVQARunConfig, message: str) -> None:
    if config.show_progress:
        print(message, file=sys.stderr, flush=True)


def main() -> None:
    args = build_parser().parse_args()
    if args.debug is not None and args.debug < 1:
        raise ValueError("--debug must be a positive integer.")
    model_version = validate_model_version_key(args.model_version)
    max_rows = args.debug if args.debug is not None else args.max_rows
    payload = run_counterfactual_vqa_generation(
        CounterfactualVQARunConfig(
            jsonl_path=args.jsonl,
            scene_graph_dir=args.scene_graph_dir,
            output_jsonl=args.output_jsonl,
            max_questions_per_row=args.max_questions_per_row,
            model_version=model_version,
            max_workers=args.max_workers,
            limit_cases=args.limit_cases,
            max_rows=max_rows,
            max_output_tokens=args.max_output_tokens,
            show_progress=not args.no_progress,
            gt_only=args.gt_only,
            counterfactual_focal_only=args.counterfactual_focal_only,
            require_graph_refs=args.require_graph_refs,
        )
    )
    print(json.dumps(payload, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
