from __future__ import annotations

import random
import re
import time
from dataclasses import dataclass
from typing import Any

import openai
import requests

from autoeval.common.image_ops import to_data_url
from autoeval.common.json_utils import safe_json_load
from autoeval.llm.gpt_client import RETRIABLE_STATUS_CODES, _http_status_code_from_error


_THINK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r"<answer\b[^>]*>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^>]+?\|>|</?s>|<pad>", re.IGNORECASE)


@dataclass
class OpenAICompatClientConfig:
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    model_id: str = "glm-4.6v-flash"
    max_output_tokens: int = 800
    max_attempts: int = 5
    retry_backoff_seconds: float = 1.0
    image_max_side: int = 1024
    timeout_seconds: float = 300.0
    disable_thinking: bool = True
    healthcheck: bool = False


def strip_reasoning_wrappers(text: str) -> str:
    candidate = _THINK_RE.sub("", str(text or "")).strip()
    answer_match = _ANSWER_RE.search(candidate)
    if answer_match:
        candidate = answer_match.group(1).strip()
    return candidate


def model_text_to_answer_payload(text: str) -> dict[str, Any] | None:
    answer = _SPECIAL_TOKEN_RE.sub("", strip_reasoning_wrappers(text)).strip()
    if not answer:
        return None
    return {
        "answer": answer,
        "confidence": 0.0,
        "raw_text": str(text or ""),
        "fallback_parser": "text_answer",
    }


def load_json_from_model_text(text: str) -> dict[str, Any] | list[Any] | None:
    cleaned = strip_reasoning_wrappers(text)
    parsed = safe_json_load(cleaned)
    if parsed is not None:
        return parsed
    candidate = _extract_first_json_value(cleaned)
    if candidate is not None:
        parsed = safe_json_load(candidate)
        if parsed is not None:
            return parsed
    for tag in ("json", ""):
        fence = rf"```{tag}\s*(.*?)```" if tag else r"```\s*(.*?)```"
        match = re.search(fence, cleaned, re.IGNORECASE | re.DOTALL)
        if match:
            parsed = safe_json_load(match.group(1))
            if parsed is not None:
                return parsed
    return None


def _extract_first_json_value(text: str) -> str | None:
    start = None
    opening = ""
    for index, char in enumerate(text):
        if char in "{[":
            start = index
            opening = char
            break
    if start is None:
        return None
    closing = "}" if opening == "{" else "]"
    stack = [closing]
    in_string = False
    escaped = False
    for index in range(start + 1, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char in "{[":
            stack.append("}" if char == "{" else "]")
            continue
        if char in "}]":
            if not stack or char != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return text[start : index + 1]
    return None


def _is_retriable_openai_compat_error(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            openai.RateLimitError,
            openai.APITimeoutError,
            openai.APIConnectionError,
            requests.Timeout,
            requests.ConnectionError,
        ),
    ):
        return True
    status_code = _http_status_code_from_error(exc)
    return status_code in RETRIABLE_STATUS_CODES


class OpenAICompatClient:
    """OpenAI-compatible chat/completions client for local VLM servers."""

    def __init__(self, config: OpenAICompatClientConfig) -> None:
        self.config = config
        self.client = openai.OpenAI(
            base_url=self.config.base_url.rstrip("/") + "/",
            api_key=self.config.api_key or "EMPTY",
            timeout=self.config.timeout_seconds,
            max_retries=0,
        )

    def available(self) -> bool:
        if not self.config.base_url or not self.config.model_id:
            return False
        if not self.config.healthcheck:
            return True
        try:
            requests.get(self.config.base_url.rstrip("/") + "/models", timeout=5).raise_for_status()
            return True
        except Exception:
            return False

    def metadata(self) -> dict[str, Any]:
        return {
            "backend_type": "openai_compat",
            "model_used": self.config.model_id,
            "deployment_name": self.config.model_id,
            "base_url": self.config.base_url,
            "available": self.available(),
            "max_attempts": self.config.max_attempts,
            "max_output_tokens": self.config.max_output_tokens,
            "image_max_side": self.config.image_max_side,
            "disable_thinking": self.config.disable_thinking,
            "transport": "openai.OpenAI.chat.completions",
        }

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_text: str,
        image_paths: list[str] | None = None,
        json_mode: bool = False,
        max_output_tokens: int | None = None,
    ) -> str:
        if not self.available():
            raise RuntimeError(
                f"OpenAI-compatible client is unavailable for model_id={self.config.model_id!r} "
                f"base_url={self.config.base_url!r}."
            )
        prompt = user_text
        if json_mode:
            prompt = (
                f"{user_text}\n\n"
                "Return only one valid JSON object. Do not include markdown, prose, or reasoning."
            )
        messages = self._build_messages(system_prompt=system_prompt, user_text=prompt, image_paths=image_paths or [])
        response = self._call_with_retries(
            messages=messages,
            max_output_tokens=max_output_tokens or self.config.max_output_tokens,
        )
        text = self._extract_text(response)
        if text.strip():
            return text
        raise RuntimeError(
            f"OpenAI-compatible request model={self.config.model_id} returned empty text."
        )

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_text: str,
        image_paths: list[str] | None = None,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any] | list[Any] | None:
        prompt = user_text
        attempts = max(2, int(self.config.max_attempts))
        for attempt in range(1, attempts + 1):
            text = self.generate_text(
                system_prompt=system_prompt,
                user_text=prompt,
                image_paths=image_paths,
                json_mode=True,
                max_output_tokens=max_output_tokens,
            )
            parsed = load_json_from_model_text(text)
            if parsed is not None:
                return parsed
            prompt = (
                f"{user_text}\n\n"
                "Your previous response was not valid JSON. Return exactly one JSON object with no "
                "markdown, no <think> block, and no explanatory text."
            )
            if attempt < attempts:
                delay = min(self.config.retry_backoff_seconds * (2 ** (attempt - 1)), 8.0)
                time.sleep(delay + random.uniform(0.0, 0.35))
        return None

    def _build_messages(self, *, system_prompt: str, user_text: str, image_paths: list[str]) -> list[dict[str, Any]]:
        user_content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for image_path in image_paths:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": to_data_url(image_path, max_side=self.config.image_max_side)},
                }
            )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _call_with_retries(self, *, messages: list[dict[str, Any]], max_output_tokens: int) -> Any:
        last_error: Exception | None = None
        for attempt in range(1, int(self.config.max_attempts) + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.config.model_id,
                    "messages": messages,
                    "max_tokens": max_output_tokens,
                    "temperature": 0,
                }
                if self.config.disable_thinking:
                    kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:  # pragma: no cover - live backend dependent
                last_error = exc
                if attempt >= int(self.config.max_attempts) or not _is_retriable_openai_compat_error(exc):
                    break
                delay = min(self.config.retry_backoff_seconds * (2 ** (attempt - 1)), 8.0)
                time.sleep(delay + random.uniform(0.0, 0.35))
        if last_error is None:
            raise RuntimeError("OpenAI-compatible request failed without returning or raising an exception.")
        status_code = _http_status_code_from_error(last_error)
        status_text = f" status={status_code}" if status_code is not None else ""
        raise RuntimeError(
            f"OpenAI-compatible request model={self.config.model_id} failed after "
            f"{self.config.max_attempts} attempts{status_text}: {type(last_error).__name__}: {last_error}"
        ) from last_error

    def _extract_text(self, response: Any) -> str:
        if hasattr(response, "choices") and response.choices:
            message = response.choices[0].message
            content = getattr(message, "content", "")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                pieces: list[str] = []
                for item in content:
                    if isinstance(item, dict) and "text" in item:
                        pieces.append(str(item["text"]))
                    elif hasattr(item, "text"):
                        pieces.append(str(item.text))
                return "".join(pieces)
        if hasattr(response, "model_dump"):
            payload = response.model_dump()
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                message = choices[0].get("message", {})
                if isinstance(message, dict):
                    return str(message.get("content", ""))
        return ""
