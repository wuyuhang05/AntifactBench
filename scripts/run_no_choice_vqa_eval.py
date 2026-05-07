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
from autoeval.llm.openai_compat_client import OpenAICompatClient, OpenAICompatClientConfig
from autoeval.llm.transformers_glm_client import TransformersGLMClient, TransformersGLMClientConfig
from autoeval.llm.transformers_vlm_client import TransformersVLMClient, TransformersVLMClientConfig
from autoeval.vqa.no_choice_vqa import (
    NoChoiceVQAEvaluator,
    build_no_choice_error_record,
    load_no_choice_vqa_jsonl,
    summarize_no_choice_vqa_eval_records,
)


DEFAULT_VQA_JSONL = "benchmark/counter_factual/no_choice_vqa.jsonl"
DEFAULT_OUTPUT_DIR = "benchmark/counter_factual/no_choice_vqa_eval_outputs"
_THREAD_LOCAL = threading.local()
_TRANSFORMERS_DEVICE_LOCK = threading.Lock()
_TRANSFORMERS_THREAD_DEVICES: dict[int, str] = {}
_TRANSFORMERS_NEXT_DEVICE_INDEX = 0


@dataclass
class NoChoiceVQAEvalRunConfig:
    vqa_jsonl: str = DEFAULT_VQA_JSONL
    output_dir: str = DEFAULT_OUTPUT_DIR
    target_backend: str = "repo_gpt"
    model_version: str = "gpt5.4"
    model_id: str = "glm-4.6v-flash"
    semantic_model_version: str | None = "gpt5.2"
    credential_name: str = "default"
    openai_base_url: str = "http://127.0.0.1:8000/v1"
    openai_api_key: str = "EMPTY"
    openai_timeout_seconds: float = 300.0
    openai_disable_thinking: bool = True
    openai_healthcheck: bool = False
    transformers_devices: str = "0,1,2,3,4,5,6,7"
    transformers_cache_dir: str | None = None
    transformers_dtype: str = "bfloat16"
    transformers_disable_thinking: bool = True
    transformers_local_files_only: bool = False
    max_workers: int = 8
    max_items: int | None = None
    max_output_tokens: int = 800
    semantic_max_output_tokens: int = 600
    image_max_side: int = 1024
    resume: bool = False
    show_progress: bool = True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a VLM on no-choice counterfactual VQA JSONL.")
    parser.add_argument("--vqa-jsonl", default=DEFAULT_VQA_JSONL)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-backend", choices=("repo_gpt", "openai_compat", "transformers_glm", "transformers_vlm"), default="repo_gpt")
    parser.add_argument("--model-version", default="gpt5.4")
    parser.add_argument("--model-id", default="glm-4.6v-flash")
    parser.add_argument("--semantic-model-version", default="gpt5.2")
    parser.add_argument("--no-semantic-judge", action="store_true")
    parser.add_argument("--openai-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--openai-api-key", default="EMPTY")
    parser.add_argument("--openai-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--openai-enable-thinking", action="store_true")
    parser.add_argument("--openai-healthcheck", action="store_true")
    parser.add_argument("--transformers-devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--transformers-cache-dir", default=None)
    parser.add_argument("--transformers-dtype", default="bfloat16")
    parser.add_argument("--transformers-enable-thinking", action="store_true")
    parser.add_argument("--transformers-local-files-only", action="store_true")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--debug", type=int, default=None, help="Alias for --max-items.")
    parser.add_argument("--max-output-tokens", type=int, default=800)
    parser.add_argument("--semantic-max-output-tokens", type=int, default=600)
    parser.add_argument("--image-max-side", type=int, default=1024)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def run_no_choice_vqa_eval(config: NoChoiceVQAEvalRunConfig) -> dict[str, Any]:
    if config.max_workers < 1:
        raise ValueError("--max-workers must be positive.")
    if config.max_output_tokens < 1:
        raise ValueError("--max-output-tokens must be positive.")
    if config.image_max_side < 1:
        raise ValueError("--image-max-side must be positive.")
    if config.target_backend not in {"repo_gpt", "openai_compat", "transformers_glm", "transformers_vlm"}:
        raise ValueError("--target-backend must be 'repo_gpt', 'openai_compat', 'transformers_glm', or 'transformers_vlm'.")

    probe_client = _build_target_client(config)
    if not probe_client.available():
        if config.target_backend == "repo_gpt":
            raise RuntimeError("No-choice VQA eval requires BASE_URL and API_KEY.")
        raise RuntimeError(
            f"No-choice VQA eval requires an available target backend={config.target_backend!r} "
            f"for model_id={config.model_id}."
        )

    items = load_no_choice_vqa_jsonl(config.vqa_jsonl, max_items=config.max_items)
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
                    record = build_no_choice_error_record(item, exc)
                    _write_item_record(item_dir, item, record)
                    records_by_index[index] = record
                    _emit_progress(config, f"[no-choice-vqa-eval] error question_id={item.get('question_id')} error={type(exc).__name__}: {exc}")
                completed += 1
                if completed == len(items) or completed % 10 == 0:
                    summary = summarize_no_choice_vqa_eval_records(list(records_by_index.values()))
                    _emit_progress(
                        config,
                        "[no-choice-vqa-eval] "
                        f"progress {completed}/{len(items)} sem_acc={summary['semantic_accuracy_excluding_errors']:.3f} "
                        f"strict_acc={summary['strict_accuracy_excluding_errors']:.3f} err={summary['error_total']}",
                    )

    records = [records_by_index[index] for index in sorted(records_by_index)]
    predictions_path = output_dir / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary = summarize_no_choice_vqa_eval_records(records)
    summary_path = output_dir / "summary.json"
    write_json(summary_path, {"config": _config_for_summary(config), "summary": summary})
    return {"output_dir": str(output_dir), "predictions_jsonl": str(predictions_path), "summary_path": str(summary_path), "summary": summary}


def _eval_item(*, config: NoChoiceVQAEvalRunConfig, item: dict[str, Any], output_dir: Path, index: int) -> dict[str, Any]:
    del index
    item_dir = output_dir / "items"
    output_path = _item_output_path(item_dir, item)
    if config.resume and output_path.exists():
        payload = read_json(output_path)
        if isinstance(payload, dict) and isinstance(payload.get("record"), dict):
            record = payload["record"]
            record["resume_reused"] = True
            return record
    evaluator = NoChoiceVQAEvaluator(
        _get_client(config),
        semantic_client=_get_semantic_client(config),
        max_output_tokens=config.max_output_tokens,
        semantic_max_output_tokens=config.semantic_max_output_tokens,
    )
    record = evaluator.evaluate_item(item)
    _write_item_record(item_dir, item, record)
    return record


def _build_target_client(config: NoChoiceVQAEvalRunConfig):
    if config.target_backend == "repo_gpt":
        return RepoGPTClient(
            GPTClientConfig(
                model_version=config.model_version,
                credential_name=config.credential_name,
                max_output_tokens=config.max_output_tokens,
                image_max_side=config.image_max_side,
            )
        )
    if config.target_backend == "openai_compat":
        return OpenAICompatClient(
            OpenAICompatClientConfig(
                base_url=config.openai_base_url,
                api_key=config.openai_api_key,
                model_id=config.model_id,
                max_output_tokens=config.max_output_tokens,
                image_max_side=config.image_max_side,
                timeout_seconds=config.openai_timeout_seconds,
                disable_thinking=config.openai_disable_thinking,
                healthcheck=config.openai_healthcheck,
            )
        )
    if config.target_backend == "transformers_glm":
        return TransformersGLMClient(
            TransformersGLMClientConfig(
                model_id=config.model_id,
                device=_assign_transformers_device(config),
                cache_dir=config.transformers_cache_dir,
                dtype=config.transformers_dtype,
                max_output_tokens=config.max_output_tokens,
                disable_thinking=config.transformers_disable_thinking,
                local_files_only=config.transformers_local_files_only,
            )
        )
    if config.target_backend == "transformers_vlm":
        return TransformersVLMClient(
            TransformersVLMClientConfig(
                model_id=config.model_id,
                device=_assign_transformers_device(config),
                cache_dir=config.transformers_cache_dir,
                dtype=config.transformers_dtype,
                max_output_tokens=config.max_output_tokens,
                disable_thinking=config.transformers_disable_thinking,
                local_files_only=config.transformers_local_files_only,
            )
        )
    raise ValueError(f"Unsupported target_backend={config.target_backend!r}.")


def _get_client(config: NoChoiceVQAEvalRunConfig):
    key = (
        config.target_backend,
        config.model_version,
        config.model_id,
        config.credential_name,
        config.openai_base_url,
        config.openai_api_key,
        config.openai_timeout_seconds,
        config.openai_disable_thinking,
        config.openai_healthcheck,
        config.transformers_devices,
        config.transformers_cache_dir,
        config.transformers_dtype,
        config.transformers_disable_thinking,
        config.transformers_local_files_only,
        config.max_output_tokens,
        config.image_max_side,
    )
    client = getattr(_THREAD_LOCAL, "client", None)
    if client is None or getattr(_THREAD_LOCAL, "client_key", None) != key:
        client = _build_target_client(config)
        _THREAD_LOCAL.client = client
        _THREAD_LOCAL.client_key = key
    return client


def _get_semantic_client(config: NoChoiceVQAEvalRunConfig) -> RepoGPTClient | None:
    if config.semantic_model_version is None:
        return None
    key = (config.semantic_model_version, config.credential_name, config.semantic_max_output_tokens)
    client = getattr(_THREAD_LOCAL, "semantic_client", None)
    if client is None or getattr(_THREAD_LOCAL, "semantic_client_key", None) != key:
        client = RepoGPTClient(
            GPTClientConfig(
                model_version=config.semantic_model_version,
                credential_name=config.credential_name,
                max_output_tokens=config.semantic_max_output_tokens,
            )
        )
        _THREAD_LOCAL.semantic_client = client
        _THREAD_LOCAL.semantic_client_key = key
    return client


def _write_item_record(item_dir: Path, item: dict[str, Any], record: dict[str, Any]) -> None:
    output_path = _item_output_path(item_dir, item)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, {"item": item, "record": record})


def _item_output_path(item_dir: Path, item: dict[str, Any]) -> Path:
    question_id = str(item.get("question_id") or "unknown")
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", question_id).strip("_") or "unknown"
    return item_dir / f"{safe_name}.json"


def _emit_progress(config: NoChoiceVQAEvalRunConfig, message: str) -> None:
    if config.show_progress:
        print(message, flush=True)


def _assign_transformers_device(config: NoChoiceVQAEvalRunConfig) -> str:
    global _TRANSFORMERS_NEXT_DEVICE_INDEX
    candidates = [
        item.strip()
        for item in str(config.transformers_devices or "").split(",")
        if item.strip()
    ]
    if not candidates:
        candidates = ["0"]
    normalized = [item if item.startswith("cuda") or item == "cpu" else f"cuda:{item}" for item in candidates]
    ident = threading.get_ident()
    with _TRANSFORMERS_DEVICE_LOCK:
        device = _TRANSFORMERS_THREAD_DEVICES.get(ident)
        if device is None:
            device = normalized[_TRANSFORMERS_NEXT_DEVICE_INDEX % len(normalized)]
            _TRANSFORMERS_THREAD_DEVICES[ident] = device
            _TRANSFORMERS_NEXT_DEVICE_INDEX += 1
        return device


def _config_for_summary(config: NoChoiceVQAEvalRunConfig) -> dict[str, Any]:
    payload = asdict(config)
    if payload.get("openai_api_key") not in {"", "EMPTY", None}:
        payload["openai_api_key"] = "<redacted>"
    return payload


def main() -> None:
    args = build_parser().parse_args()
    max_items = args.debug if args.debug is not None else args.max_items
    model_version = validate_model_version_key(args.model_version) if args.target_backend == "repo_gpt" else args.model_version
    semantic_model_version = None if args.no_semantic_judge else validate_model_version_key(args.semantic_model_version)
    result = run_no_choice_vqa_eval(
        NoChoiceVQAEvalRunConfig(
            vqa_jsonl=args.vqa_jsonl,
            output_dir=args.output_dir,
            target_backend=args.target_backend,
            model_version=model_version,
            model_id=args.model_id,
            semantic_model_version=semantic_model_version,
            openai_base_url=args.openai_base_url,
            openai_api_key=args.openai_api_key,
            openai_timeout_seconds=args.openai_timeout_seconds,
            openai_disable_thinking=not args.openai_enable_thinking,
            openai_healthcheck=args.openai_healthcheck,
            transformers_devices=args.transformers_devices,
            transformers_cache_dir=args.transformers_cache_dir,
            transformers_dtype=args.transformers_dtype,
            transformers_disable_thinking=not args.transformers_enable_thinking,
            transformers_local_files_only=args.transformers_local_files_only,
            max_workers=args.max_workers,
            max_items=max_items,
            max_output_tokens=args.max_output_tokens,
            semantic_max_output_tokens=args.semantic_max_output_tokens,
            image_max_side=args.image_max_side,
            resume=args.resume,
            show_progress=not args.no_progress,
        )
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
