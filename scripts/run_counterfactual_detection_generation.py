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
from autoeval.vqa.counterfactual_detection import CounterfactualDetectionClaimGenerator


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL = str(ARTIFACT_ROOT / "examples" / "smoke_eval" / "benchmark.jsonl")
DEFAULT_SCENE_GRAPH_DIR = str(ARTIFACT_ROOT / "examples" / "smoke_eval" / "scene_graphs")


@dataclass
class DetectionGenerationRunConfig:
    jsonl_path: str
    scene_graph_dir: str
    output_jsonl: str
    max_pairs_per_row: int = 2
    model_version: str = "gpt5.2"
    credential_name: str = "default"
    max_workers: int = 1
    limit_cases: int | None = None
    max_rows: int | None = None
    max_output_tokens: int = 6000
    show_progress: bool = True
    gt_only: bool = True
    require_graph_refs: bool = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate balanced counterfactual detection claims from benchmark rows and scene graphs.")
    parser.add_argument("--jsonl", default=DEFAULT_JSONL)
    parser.add_argument("--scene-graph-dir", default=DEFAULT_SCENE_GRAPH_DIR)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--max-pairs-per-row", type=int, default=2)
    parser.add_argument("--model-version", default="gpt5.2")
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--limit-cases", type=int, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--debug", type=int, default=None, help="Alias for --max-rows.")
    parser.add_argument("--max-output-tokens", type=int, default=6000)
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--all-rows", action="store_true", help="Generate for all aligned rows instead of gt-image rows only.")
    parser.add_argument("--require-graph-refs", action="store_true")
    return parser


def run_counterfactual_detection_generation(config: DetectionGenerationRunConfig) -> dict[str, Any]:
    if config.max_pairs_per_row < 1:
        raise ValueError("--max-pairs-per-row must be positive.")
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
        raise RuntimeError("Counterfactual detection claim generation requires BASE_URL and API_KEY.")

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
                executor.submit(_generate_row_claims, config=config, row=row, index=index): index
                for index, row in enumerate(rows, start=1)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    records_by_index[index] = future.result()
                except Exception as exc:
                    row = rows[index - 1]
                    records_by_index[index] = _row_error_record(config=config, index=index, row=row, error=exc)
                    _emit_progress(config, f"[counterfactual-detection] error testcase_id={row.testcase_id} row_id={row.row_id} error={type(exc).__name__}: {exc}")
                completed += 1
                if completed == len(rows) or completed % 5 == 0:
                    _emit_progress(config, f"[counterfactual-detection] progress {completed}/{len(rows)}")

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
    return {"output_jsonl": str(output_path), "summary_path": str(summary_path), "summary": summary}


def _generate_row_claims(*, config: DetectionGenerationRunConfig, row: BenchmarkRow, index: int) -> dict[str, Any]:
    scene_graph_path = Path(config.scene_graph_dir) / f"{row.testcase_id}.json"
    scene_graph = load_scene_graph(scene_graph_path)
    client = RepoGPTClient(
        GPTClientConfig(
            model_version=config.model_version,
            credential_name=config.credential_name,
            max_output_tokens=config.max_output_tokens,
        )
    )
    generator = CounterfactualDetectionClaimGenerator(
        client,
        max_pairs_per_row=config.max_pairs_per_row,
        max_output_tokens=config.max_output_tokens,
    )
    items = generator.generate_for_row(row=row, scene_graph=scene_graph)
    if config.require_graph_refs:
        items = [item for item in items if item.get("graph_refs")]
    for item in items:
        if config.gt_only:
            item["source_pair_id"] = f"{row.testcase_id}__gt"
            item["source_image_role"] = "gt_image"
    return {
        "index": index,
        "source_row_id": row.row_id,
        "testcase_id": row.testcase_id,
        "image_path": row.image_path,
        "scene_graph_path": str(scene_graph_path),
        "claim_count": len(items),
        "is_error": False,
        "items": items,
    }


def _row_error_record(*, config: DetectionGenerationRunConfig, index: int, row: BenchmarkRow, error: Exception) -> dict[str, Any]:
    scene_graph_path = Path(config.scene_graph_dir) / f"{row.testcase_id}.json"
    return {
        "index": index,
        "source_row_id": row.row_id,
        "testcase_id": row.testcase_id,
        "image_path": row.image_path,
        "scene_graph_path": str(scene_graph_path),
        "claim_count": 0,
        "is_error": True,
        "error": f"{type(error).__name__}: {error}",
        "items": [],
    }


def _summarize(*, records: list[dict[str, Any]], items: list[dict[str, Any]], config: DetectionGenerationRunConfig) -> dict[str, Any]:
    valid_records = [record for record in records if not record.get("is_error")]
    polarity_counts = Counter(str(item.get("claim_polarity", "")) for item in items)
    obligation_type_counts = Counter(str(item.get("obligation_type", "")) for item in items)
    return {
        "row_total": len(records),
        "valid_row_total": len(valid_records),
        "error_total": len(records) - len(valid_records),
        "claim_total": len(items),
        "claim_pair_total": len({item.get("claim_pair_id") for item in items}),
        "max_pairs_per_row": min(int(config.max_pairs_per_row), 2),
        "gt_only": bool(config.gt_only),
        "mean_claims_per_valid_row": (len(items) / len(valid_records)) if valid_records else 0.0,
        "claim_polarity_counts": dict(sorted(polarity_counts.items())),
        "obligation_type_counts": dict(sorted(obligation_type_counts.items())),
        "errors": [
            {"source_row_id": record.get("source_row_id"), "testcase_id": record.get("testcase_id"), "error": record.get("error")}
            for record in records
            if record.get("is_error")
        ],
    }


def _is_gt_image_row(row: BenchmarkRow) -> bool:
    img_path = str(row.img_path or row.image_path)
    return "_gt." in img_path or img_path.endswith("_gt.png")


def _emit_progress(config: DetectionGenerationRunConfig, message: str) -> None:
    if config.show_progress:
        print(message, file=sys.stderr, flush=True)


def main() -> None:
    args = build_parser().parse_args()
    if args.debug is not None and args.debug < 1:
        raise ValueError("--debug must be a positive integer.")
    model_version = validate_model_version_key(args.model_version)
    max_rows = args.debug if args.debug is not None else args.max_rows
    result = run_counterfactual_detection_generation(
        DetectionGenerationRunConfig(
            jsonl_path=args.jsonl,
            scene_graph_dir=args.scene_graph_dir,
            output_jsonl=args.output_jsonl,
            max_pairs_per_row=args.max_pairs_per_row,
            model_version=model_version,
            max_workers=args.max_workers,
            limit_cases=args.limit_cases,
            max_rows=max_rows,
            max_output_tokens=args.max_output_tokens,
            show_progress=not args.no_progress,
            gt_only=not args.all_rows,
            require_graph_refs=args.require_graph_refs,
        )
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
