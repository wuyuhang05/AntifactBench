from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from autoeval.common.json_utils import read_json, write_json
from autoeval.llm.gpt_client import GPTClientConfig, RepoGPTClient, validate_model_version_key
from autoeval.vqa.counterfactual_vqa_eval import (
    CounterfactualVQAEvaluator,
    build_error_record,
    load_vqa_jsonl,
    summarize_vqa_eval_records,
)


DEFAULT_VQA_JSONL = (
    "benchmark/counter_factual/gpt5.2_all/"
    "counterfactual_vqa_gpt52_scenegraph_gt_only_counterfactual_focal_regen_coverage_20260427.jsonl"
)
DEFAULT_OUTPUT_DIR = "benchmark/counter_factual/gpt5.2_all/vqa_eval_outputs/gpt5.4_counterfactual_vqa_20260427"
_THREAD_LOCAL = threading.local()


@dataclass
class CounterfactualVQAEvalRunConfig:
    vqa_jsonl: str = DEFAULT_VQA_JSONL
    output_dir: str = DEFAULT_OUTPUT_DIR
    model_version: str = "gpt5.4"
    credential_name: str = "default"
    max_workers: int = 8
    max_items: int | None = None
    max_output_tokens: int = 800
    image_max_side: int = 1024
    resume: bool = False
    show_progress: bool = True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a VLM on counterfactual VQA JSONL and report accuracy.")
    parser.add_argument("--vqa-jsonl", default=DEFAULT_VQA_JSONL)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model-version", default="gpt5.4")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--debug", type=int, default=None, help="Alias for --max-items.")
    parser.add_argument("--max-output-tokens", type=int, default=800)
    parser.add_argument("--image-max-side", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def run_counterfactual_vqa_eval(config: CounterfactualVQAEvalRunConfig) -> dict[str, Any]:
    if config.max_workers < 1:
        raise ValueError("--max-workers must be positive.")
    if config.max_output_tokens < 1:
        raise ValueError("--max-output-tokens must be positive.")
    if config.image_max_side < 1:
        raise ValueError("--image-max-side must be positive.")

    probe_client = RepoGPTClient(
        GPTClientConfig(
            model_version=config.model_version,
            credential_name=config.credential_name,
            max_output_tokens=config.max_output_tokens,
            image_max_side=config.image_max_side,
        )
    )
    if not probe_client.available():
        raise RuntimeError("Counterfactual VQA eval requires BASE_URL and API_KEY.")

    items = load_vqa_jsonl(config.vqa_jsonl, max_items=config.max_items)
    output_dir = Path(config.output_dir)
    item_dir = output_dir / "items"
    item_dir.mkdir(parents=True, exist_ok=True)

    records_by_index: dict[int, dict[str, Any]] = {}
    worker_count = min(max(1, int(config.max_workers)), len(items)) if items else 0
    completed = 0
    if worker_count > 0:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(_eval_item, config=config, item=item, output_dir=output_dir, index=index): index
                for index, item in enumerate(items, start=1)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    records_by_index[index] = future.result()
                except Exception as exc:
                    item = items[index - 1]
                    record = build_error_record(item, exc)
                    _write_item_record(item_dir, item, record)
                    records_by_index[index] = record
                    _emit_progress(
                        config,
                        f"[counterfactual-vqa-eval] error question_id={item.get('question_id')} "
                        f"error={type(exc).__name__}: {exc}",
                    )
                completed += 1
                if completed == len(items) or completed % 10 == 0:
                    summary = summarize_vqa_eval_records(list(records_by_index.values()))
                    _emit_progress(
                        config,
                        "[counterfactual-vqa-eval] "
                        f"progress {completed}/{len(items)} acc={summary['accuracy_excluding_errors']:.3f} "
                        f"err={summary['error_total']}",
                    )

    records = [records_by_index[index] for index in sorted(records_by_index)]
    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = summarize_vqa_eval_records(records)
    summary_path = output_dir / "summary.json"
    write_json(
        summary_path,
        {
            "config": asdict(config),
            "summary": summary,
        },
    )
    return {
        "output_dir": str(output_dir),
        "predictions_jsonl": str(predictions_path),
        "summary_path": str(summary_path),
        "summary": summary,
    }


def _eval_item(
    *,
    config: CounterfactualVQAEvalRunConfig,
    item: dict[str, Any],
    output_dir: Path,
    index: int,
) -> dict[str, Any]:
    del index
    item_dir = output_dir / "items"
    output_path = _item_output_path(item_dir, item)
    if config.resume and output_path.exists():
        payload = read_json(output_path)
        if isinstance(payload, dict) and isinstance(payload.get("record"), dict):
            record = payload["record"]
            record["resume_reused"] = True
            return record
    evaluator = CounterfactualVQAEvaluator(_get_client(config), max_output_tokens=config.max_output_tokens)
    record = evaluator.evaluate_item(item)
    _write_item_record(item_dir, item, record)
    return record


def _get_client(config: CounterfactualVQAEvalRunConfig) -> RepoGPTClient:
    client = getattr(_THREAD_LOCAL, "client", None)
    current_key = getattr(_THREAD_LOCAL, "client_key", None)
    desired_key = (
        config.model_version,
        config.credential_name,
        config.max_output_tokens,
        config.image_max_side,
    )
    if client is None or current_key != desired_key:
        client = RepoGPTClient(
            GPTClientConfig(
                model_version=config.model_version,
                credential_name=config.credential_name,
                max_output_tokens=config.max_output_tokens,
                image_max_side=config.image_max_side,
            )
        )
        _THREAD_LOCAL.client = client
        _THREAD_LOCAL.client_key = desired_key
    return client


def _write_item_record(item_dir: Path, item: dict[str, Any], record: dict[str, Any]) -> None:
    output_path = _item_output_path(item_dir, item)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, {"item": item, "record": record})


def _item_output_path(item_dir: Path, item: dict[str, Any]) -> Path:
    question_id = str(item.get("question_id") or "unknown")
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", question_id).strip("_") or "unknown"
    return item_dir / f"{safe_name}.json"


def _emit_progress(config: CounterfactualVQAEvalRunConfig, message: str) -> None:
    if config.show_progress:
        print(message, flush=True)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    max_items = args.debug if args.debug is not None else args.max_items
    model_version = validate_model_version_key(args.model_version)
    result = run_counterfactual_vqa_eval(
        CounterfactualVQAEvalRunConfig(
            vqa_jsonl=args.vqa_jsonl,
            output_dir=args.output_dir,
            model_version=model_version,
            max_workers=args.max_workers,
            max_items=max_items,
            max_output_tokens=args.max_output_tokens,
            image_max_side=args.image_max_side,
            resume=args.resume,
            show_progress=not args.no_progress,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
