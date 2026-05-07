from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from autoeval.common.json_utils import write_json
from models.api.gpt import MODEL_VERSIONS


DEFAULT_BENCHMARK_ROOT = "benchmark/counter_factual/final/no_choice_vqa_hard_gpt52_resultaware_300_20260428"
SCORING_KEYS = (
    "total",
    "valid_total",
    "error_total",
    "strict_correct",
    "semantic_correct",
    "strict_accuracy",
    "semantic_accuracy",
    "strict_accuracy_excluding_errors",
    "semantic_accuracy_excluding_errors",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Finalize a no-choice VQA eval run into result.json and overview files.")
    parser.add_argument("--benchmark-root", default=DEFAULT_BENCHMARK_ROOT)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-deployment", required=True)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--data-parallel-size", type=int, default=None)
    parser.add_argument("--semantic-model-key", default="gpt5.2")
    parser.add_argument("--semantic-model-deployment", default=None)
    parser.add_argument("--no-update-manifest", action="store_true")
    return parser


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def finalize_no_choice_vqa_result(
    *,
    benchmark_root: Path,
    result_dir: Path,
    model_key: str,
    model_deployment: str,
    semantic_model_key: str,
    semantic_model_deployment: str | None,
    backend: str | None,
    data_parallel_size: int | None,
    update_manifest: bool,
) -> dict[str, Any]:
    manifest_path = benchmark_root / "MANIFEST.json"
    overview_path = benchmark_root / "results_overview.json"
    summary_path = result_dir / "summary.json"
    predictions_path = result_dir / "predictions.jsonl"
    result_path = result_dir / "result.json"

    manifest = load_json(manifest_path)
    summary_payload = load_json(summary_path)
    summary = summary_payload["summary"]
    benchmark = manifest["benchmark"]
    semantic_deployment = semantic_model_deployment or MODEL_VERSIONS.get(semantic_model_key, semantic_model_key)

    scoring = {"primary_metric": "semantic_accuracy"}
    for key in SCORING_KEYS:
        scoring[key] = summary[key]

    result: dict[str, Any] = {
        "benchmark_version": manifest["benchmark_version"],
        "benchmark_path": benchmark["path"],
        "benchmark_sha256": benchmark["sha256"],
        "model_key": model_key,
        "model_deployment": model_deployment,
        "task": manifest["task"],
        "semantic_judge_model_key": semantic_model_key,
        "semantic_judge_model_deployment": semantic_deployment,
        "scoring": scoring,
        "artifacts": {
            "predictions_jsonl": str(predictions_path),
            "predictions_sha256": sha256_file(predictions_path),
            "summary_json": str(summary_path),
            "summary_sha256": sha256_file(summary_path),
        },
    }
    if backend:
        result["backend"] = backend
    if data_parallel_size is not None:
        result["data_parallel_size"] = int(data_parallel_size)

    write_json(result_path, result)

    entry = {"result_json": str(result_path), **scoring}
    if backend:
        entry["backend"] = backend
    if data_parallel_size is not None:
        entry["data_parallel_size"] = int(data_parallel_size)

    if update_manifest:
        manifest.setdefault("baseline_results", {})[model_key] = entry
        write_json(manifest_path, manifest)
        overview = {
            "benchmark_version": manifest["benchmark_version"],
            "benchmark_path": benchmark["path"],
            "benchmark_sha256": benchmark["sha256"],
            "results": manifest.get("baseline_results", {}),
        }
        write_json(overview_path, overview)

    return {
        "result_json": str(result_path),
        "overview_json": str(overview_path) if update_manifest else None,
        "manifest_json": str(manifest_path) if update_manifest else None,
        "metrics": scoring,
    }


def main() -> None:
    args = build_parser().parse_args()
    output = finalize_no_choice_vqa_result(
        benchmark_root=Path(args.benchmark_root),
        result_dir=Path(args.result_dir),
        model_key=args.model_key,
        model_deployment=args.model_deployment,
        semantic_model_key=args.semantic_model_key,
        semantic_model_deployment=args.semantic_model_deployment,
        backend=args.backend,
        data_parallel_size=args.data_parallel_size,
        update_manifest=not args.no_update_manifest,
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
