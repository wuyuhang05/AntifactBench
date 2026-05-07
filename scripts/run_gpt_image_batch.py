from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import base64
import json
import math
import os
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate images in parallel from passed prompt samples.")
    parser.add_argument(
        "--input-jsonl",
        default="outputs/counter_real_synth_1000_image_desc_gpt54_run1/passed_samples.jsonl",
        help="Path to JSONL file containing generated_prompt and sample_id.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/gpt_image_1p5_batch_run1",
        help="Directory for generated images and manifests.",
    )
    parser.add_argument("--model", default="gpt-image-1.5")
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--max-workers", type=int, default=0, help="0 means auto-compute from rate limits.")
    parser.add_argument("--qpm", type=int, default=500, help="Request budget per minute.")
    parser.add_argument("--tpm", type=int, default=5_000_000, help="Token budget per minute.")
    parser.add_argument(
        "--assumed-latency-seconds",
        type=float,
        default=6.0,
        help="Used only for auto worker recommendation.",
    )
    parser.add_argument(
        "--utilization",
        type=float,
        default=0.85,
        help="Client-side rate target as a fraction of provided qpm/tpm.",
    )
    parser.add_argument("--size", default="1024x1024")
    parser.add_argument("--quality", default="medium")
    parser.add_argument("--output-format", choices=("png", "jpeg", "webp"), default="jpeg")
    parser.add_argument("--output-compression", type=int, default=90)
    parser.add_argument("--moderation", choices=("auto", "low"), default="auto")
    parser.add_argument("--background", choices=("opaque", "transparent", "auto"), default="auto")
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Skip samples already recorded as succeeded.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and exit without calling the API.")
    parser.add_argument("--api-key-env", default="API_KEY")
    parser.add_argument("--base-url-env", default="BASE_URL")
    return parser.parse_args()


@dataclass(frozen=True)
class PromptSample:
    sample_id: str
    prompt: str
    attempt_id: int | None


class SlidingWindowRateLimiter:
    def __init__(self, *, request_budget_per_minute: int, token_budget_per_minute: int) -> None:
        self.request_budget_per_minute = max(1, int(request_budget_per_minute))
        self.token_budget_per_minute = max(1, int(token_budget_per_minute))
        self._request_times: deque[float] = deque()
        self._token_events: deque[tuple[float, int]] = deque()
        self._token_total = 0
        self._lock = threading.Lock()

    def _evict_old(self, now: float) -> None:
        cutoff = now - 60.0
        while self._request_times and self._request_times[0] <= cutoff:
            self._request_times.popleft()
        while self._token_events and self._token_events[0][0] <= cutoff:
            _, spent = self._token_events.popleft()
            self._token_total -= spent

    def acquire(self, estimated_tokens: int) -> None:
        estimated_tokens = max(1, int(estimated_tokens))
        while True:
            sleep_for = 0.05
            with self._lock:
                now = time.monotonic()
                self._evict_old(now)
                request_ok = len(self._request_times) < self.request_budget_per_minute
                token_ok = (self._token_total + estimated_tokens) <= self.token_budget_per_minute
                if request_ok and token_ok:
                    self._request_times.append(now)
                    self._token_events.append((now, estimated_tokens))
                    self._token_total += estimated_tokens
                    return
                candidates: list[float] = []
                if self._request_times and not request_ok:
                    candidates.append(max(0.05, 60.0 - (now - self._request_times[0])))
                if self._token_events and not token_ok:
                    candidates.append(max(0.05, 60.0 - (now - self._token_events[0][0])))
                if candidates:
                    sleep_for = min(candidates)
            time.sleep(sleep_for)


class OpenAIImageClientFactory:
    def __init__(self, *, api_key: str, base_url: str | None, timeout_seconds: float, default_headers: dict[str, str] | None = None) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.default_headers = default_headers
        self._local = threading.local()

    def client(self) -> OpenAI:
        if not hasattr(self._local, "client"):
            self._local.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout_seconds,
                max_retries=0,
                default_headers=self.default_headers,
            )
        return self._local.client


def load_prompt_samples(path: Path, *, max_images: int) -> list[PromptSample]:
    samples: list[PromptSample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            prompt = str(payload.get("generated_prompt") or "").strip()
            sample_id = str(payload.get("sample_id") or "").strip()
            if not prompt or not sample_id:
                continue
            attempt_value = payload.get("attempt_id")
            attempt_id = int(attempt_value) if isinstance(attempt_value, int) else None
            samples.append(PromptSample(sample_id=sample_id, prompt=prompt, attempt_id=attempt_id))
            if len(samples) >= max_images:
                break
    return samples


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def estimate_prompt_tokens(prompt: str) -> int:
    return max(16, math.ceil(len(prompt) / 4.0) + 16)


def summarize_prompts(samples: list[PromptSample]) -> dict[str, float]:
    if not samples:
        return {
            "count": 0,
            "avg_chars": 0.0,
            "avg_estimated_tokens": 0.0,
            "max_estimated_tokens": 0.0,
        }
    char_counts = [len(sample.prompt) for sample in samples]
    token_counts = [estimate_prompt_tokens(sample.prompt) for sample in samples]
    return {
        "count": float(len(samples)),
        "avg_chars": sum(char_counts) / len(char_counts),
        "avg_estimated_tokens": sum(token_counts) / len(token_counts),
        "max_estimated_tokens": float(max(token_counts)),
    }


def recommend_workers(
    *,
    qpm: int,
    tpm: int,
    avg_estimated_tokens: float,
    assumed_latency_seconds: float,
    utilization: float,
) -> dict[str, float]:
    effective_qpm = max(1.0, qpm * utilization)
    token_limited_rpm = float("inf")
    if avg_estimated_tokens > 0:
        token_limited_rpm = (tpm * utilization) / avg_estimated_tokens
    sustainable_rpm = min(effective_qpm, token_limited_rpm)
    workers = max(1, int(math.floor((sustainable_rpm * assumed_latency_seconds) / 60.0)))
    return {
        "effective_qpm": effective_qpm,
        "token_limited_rpm": token_limited_rpm,
        "sustainable_rpm": sustainable_rpm,
        "recommended_workers": float(workers),
    }


def save_image_bytes(image_bytes: bytes, *, output_dir: Path, sample_id: str, output_format: str) -> Path:
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    image_path = images_dir / f"{sample_id}.{output_format}"
    image_path.write_bytes(image_bytes)
    return image_path


def invoke_image_generation(
    *,
    sample: PromptSample,
    client_factory: OpenAIImageClientFactory,
    model: str,
    size: str,
    quality: str,
    output_format: str,
    output_compression: int,
    moderation: str,
    background: str,
    max_retries: int,
) -> tuple[bytes, dict[str, Any]]:
    started = time.time()
    delay_seconds = 2.0
    for attempt in range(1, max_retries + 2):
        try:
            result = client_factory.client().images.generate(
                model=model,
                prompt=sample.prompt,
                size=size,
                quality=quality,
                output_format=output_format,
                output_compression=output_compression,
                moderation=moderation,
                background=background,
                response_format="b64_json",
                n=1,
            )
            if not result.data:
                raise RuntimeError("Image API returned an empty data list")
            image_base64 = result.data[0].b64_json
            if not image_base64:
                raise RuntimeError("Image API response missing b64_json payload")
            return (
                base64.b64decode(image_base64),
                {
                    "latency_seconds": time.time() - started,
                    "attempt_count": attempt,
                    "revised_prompt": getattr(result.data[0], "revised_prompt", None),
                },
            )
        except (RateLimitError, APITimeoutError, APIConnectionError, APIError) as exc:
            if attempt > max_retries:
                raise RuntimeError(f"{type(exc).__name__}: {exc}") from exc
            time.sleep(delay_seconds)
            delay_seconds = min(delay_seconds * 2.0, 30.0)
    raise RuntimeError(f"Failed to generate image for {sample.sample_id}")


def resolve_api_config(args: argparse.Namespace) -> tuple[str | None, str | None, dict[str, str] | None, str]:
    api_key = os.environ.get(args.api_key_env)
    base_url = os.environ.get(args.base_url_env)
    default_headers: dict[str, str] | None = None
    auth_source = "api_key_env"
    auth_header = os.environ.get("IMAGE_API_AUTH_HEADER", "").strip()

    if api_key and base_url and not base_url.startswith(("http://", "https://")):
        base_url = f"https://{base_url}"
    image_api_path = os.environ.get("IMAGE_API_PATH", "").strip()
    if api_key and base_url and image_api_path:
        if not image_api_path.startswith("/"):
            image_api_path = f"/{image_api_path}"
        base_url = f"{base_url.rstrip('/')}{image_api_path}"
    if api_key and auth_header:
        default_headers = {auth_header: api_key}
        auth_source = "custom_auth_header"

    return api_key, base_url, default_headers, auth_source


def main() -> None:
    args = parse_args()
    api_key, base_url, default_headers, auth_source = resolve_api_config(args)
    if not api_key and not args.dry_run:
        raise RuntimeError(
            f"Missing API key: expected env var {args.api_key_env}. "
            "Export it before running this batch generator."
        )

    input_path = Path(args.input_jsonl)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    success_path = output_dir / "generated_images.jsonl"
    failure_path = output_dir / "failed_images.jsonl"
    state_path = output_dir / "batch_state.json"

    samples = load_prompt_samples(input_path, max_images=args.max_images)
    prompt_summary = summarize_prompts(samples)
    worker_plan = recommend_workers(
        qpm=args.qpm,
        tpm=args.tpm,
        avg_estimated_tokens=prompt_summary["avg_estimated_tokens"],
        assumed_latency_seconds=args.assumed_latency_seconds,
        utilization=args.utilization,
    )
    effective_qpm = max(1, int(args.qpm * args.utilization))
    effective_tpm = max(1, int(args.tpm * args.utilization))
    max_workers = args.max_workers or int(worker_plan["recommended_workers"])

    completed_success_rows = read_jsonl(success_path) if args.resume else []
    completed_failure_rows = read_jsonl(failure_path) if args.resume else []
    completed_success_ids = {
        str(row.get("sample_id") or "")
        for row in completed_success_rows
        if row.get("status") == "succeeded"
    }
    pending_samples = [sample for sample in samples if sample.sample_id not in completed_success_ids]

    plan = {
        "input_jsonl": str(input_path),
        "output_dir": str(output_dir),
        "model": args.model,
        "sample_count": len(samples),
        "pending_count": len(pending_samples),
        "prompt_summary": prompt_summary,
        "rate_limits": {
            "qpm": args.qpm,
            "tpm": args.tpm,
            "effective_qpm": effective_qpm,
            "effective_tpm": effective_tpm,
            "assumed_latency_seconds": args.assumed_latency_seconds,
            "utilization": args.utilization,
        },
        "worker_plan": worker_plan,
        "selected_max_workers": max_workers,
        "image_options": {
            "size": args.size,
            "quality": args.quality,
            "output_format": args.output_format,
            "output_compression": args.output_compression,
            "moderation": args.moderation,
            "background": args.background,
        },
        "resume": args.resume,
        "existing_successes": len(completed_success_rows),
        "existing_failures": len(completed_failure_rows),
        "resolved_base_url": base_url,
        "auth_source": auth_source,
        "started_at_unix": time.time(),
    }
    write_json(state_path, plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)

    if args.dry_run:
        return

    limiter = SlidingWindowRateLimiter(
        request_budget_per_minute=effective_qpm,
        token_budget_per_minute=effective_tpm,
    )
    client_factory = OpenAIImageClientFactory(
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=args.timeout_seconds,
        default_headers=default_headers,
    )
    lock = threading.Lock()
    submitted = 0
    completed = 0
    succeeded = len(completed_success_rows)
    failed = len(completed_failure_rows)
    started = time.time()
    futures: dict[Future[dict[str, Any]], PromptSample] = {}

    def submit_sample(executor: ThreadPoolExecutor, sample: PromptSample) -> Future[dict[str, Any]]:
        estimated_tokens = estimate_prompt_tokens(sample.prompt)

        def _task() -> dict[str, Any]:
            limiter.acquire(estimated_tokens)
            image_bytes, meta = invoke_image_generation(
                sample=sample,
                client_factory=client_factory,
                model=args.model,
                size=args.size,
                quality=args.quality,
                output_format=args.output_format,
                output_compression=args.output_compression,
                moderation=args.moderation,
                background=args.background,
                max_retries=args.max_retries,
            )
            image_path = save_image_bytes(
                image_bytes,
                output_dir=output_dir,
                sample_id=sample.sample_id,
                output_format=args.output_format,
            )
            return {
                "sample_id": sample.sample_id,
                "attempt_id": sample.attempt_id,
                "status": "succeeded",
                "prompt": sample.prompt,
                "image_path": str(image_path),
                "estimated_input_tokens": estimated_tokens,
                "model": args.model,
                "size": args.size,
                "quality": args.quality,
                "output_format": args.output_format,
                "output_compression": args.output_compression,
                "moderation": args.moderation,
                "background": args.background,
                **meta,
            }

        return executor.submit(_task)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        while submitted < min(max_workers, len(pending_samples)):
            sample = pending_samples[submitted]
            futures[submit_sample(executor, sample)] = sample
            submitted += 1

        while futures:
            done, _ = wait(set(futures), return_when=FIRST_COMPLETED)
            for future in done:
                sample = futures.pop(future)
                completed += 1
                try:
                    payload = future.result()
                    with lock:
                        append_jsonl(success_path, payload)
                        succeeded += 1
                    print(
                        f"[progress] submitted={submitted} completed={completed} "
                        f"succeeded={succeeded} failed={failed} sample={sample.sample_id}",
                        flush=True,
                    )
                except Exception as exc:
                    failure_payload = {
                        "sample_id": sample.sample_id,
                        "attempt_id": sample.attempt_id,
                        "status": "failed",
                        "prompt": sample.prompt,
                        "model": args.model,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    with lock:
                        append_jsonl(failure_path, failure_payload)
                        failed += 1
                    print(
                        f"[progress] submitted={submitted} completed={completed} "
                        f"succeeded={succeeded} failed={failed} sample={sample.sample_id} failed_now",
                        flush=True,
                    )
                if submitted < len(pending_samples):
                    next_sample = pending_samples[submitted]
                    futures[submit_sample(executor, next_sample)] = next_sample
                    submitted += 1
                write_json(
                    state_path,
                    {
                        **plan,
                        "submitted": submitted,
                        "completed": completed,
                        "succeeded": succeeded,
                        "failed": failed,
                        "elapsed_seconds": time.time() - started,
                        "updated_at_unix": time.time(),
                    },
                )

    write_json(
        state_path,
        {
            **plan,
            "submitted": submitted,
            "completed": completed,
            "succeeded": succeeded,
            "failed": failed,
            "elapsed_seconds": time.time() - started,
            "finished_at_unix": time.time(),
        },
    )


if __name__ == "__main__":
    main()
