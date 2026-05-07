from __future__ import annotations

import contextlib
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import openai
import requests

from autoeval.common.image_ops import to_data_url
from autoeval.common.json_utils import safe_json_load
from models.api.gpt import MODEL_VERSIONS, MultiGPTModelPool, TIMEOUT, extract_text_from_response


# Some OpenAI-compatible gateways return transient auth-style errors for
# otherwise valid credentials, especially on image-heavy requests.
RETRIABLE_STATUS_CODES = {401, 403, 408, 409, 425, 429, 500, 502, 503, 504}
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^>]+?\|>|</?s>|<pad>", re.IGNORECASE)


class _CompatResponse(dict):
    def model_dump(self) -> dict[str, Any]:
        return dict(self)


class _ResponsesCompat:
    def __init__(self, client: openai.AzureOpenAI) -> None:
        self.client = client

    def create(self, *, input: list[dict[str, Any]], **kwargs: Any) -> _CompatResponse:
        normalized_input: list[dict[str, Any]] = []
        for message in input:
            role = str(message.get("role", "user"))
            content = message.get("content", [])
            normalized_content: list[dict[str, Any]] = []
            if isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    item_type = str(item.get("type", ""))
                    if item_type == "text":
                        normalized_content.append(
                            {
                                "type": "input_text",
                                "text": str(item.get("text", "")),
                            }
                        )
                    elif item_type == "image_url":
                        image_payload = item.get("image_url", {})
                        image_url = image_payload.get("url") if isinstance(image_payload, dict) else image_payload
                        normalized_content.append(
                            {
                                "type": "input_image",
                                "image_url": str(image_url or ""),
                            }
                        )
                    else:
                        normalized_content.append(dict(item))
            normalized_input.append({"role": role, "content": normalized_content})

        payload = {
            "model": kwargs.pop("model"),
            "input": normalized_input,
            "max_output_tokens": kwargs.pop("max_output_tokens", None),
        }
        if payload["max_output_tokens"] is None:
            payload.pop("max_output_tokens")
        if "temperature" in kwargs:
            payload["temperature"] = kwargs.pop("temperature")
        response_format = kwargs.pop("response_format", None)
        if response_format is not None:
            payload["text"] = {"format": response_format}
        text_cfg = kwargs.pop("text", None)
        if text_cfg is not None:
            payload["text"] = text_cfg
        payload.update(kwargs)

        headers = {
            "Authorization": f"Bearer {self.client.api_key}",
            "Content-Type": "application/json",
        }
        base_url = os.environ.get("BASE_URL", "").rstrip("/")
        if not base_url:
            raise RuntimeError("BASE_URL is not set.")
        if not base_url.startswith(("http://", "https://")):
            base_url = f"https://{base_url}"
        responses_path = os.environ.get("API_RESPONSES_PATH", "/responses").strip() or "/responses"
        if not responses_path.startswith("/"):
            responses_path = f"/{responses_path}"
        response = requests.post(
            f"{base_url}{responses_path}",
            headers=headers,
            json=payload,
            timeout=TIMEOUT,
        )
        if not response.ok:
            body = response.text[:1000]
            raise requests.HTTPError(
                f"{response.status_code} Client Error for url: {response.url}; body={body}",
                response=response,
            )
        return _CompatResponse(response.json())


def _install_azure_responses_compat() -> None:
    if hasattr(openai.AzureOpenAI, "responses"):
        return

    def _responses(self: openai.AzureOpenAI) -> _ResponsesCompat:
        return _ResponsesCompat(self)

    openai.AzureOpenAI.responses = property(_responses)  # type: ignore[attr-defined]


@dataclass
class GPTClientConfig:
    model_version: str
    credential_name: str = "default"
    max_output_tokens: int = 10000
    max_attempts: int = 5
    retry_backoff_seconds: float = 1.0
    image_max_side: int = 1024


def validate_model_version_key(model_version: str) -> str:
    candidate = str(model_version or "").strip()
    if candidate in MODEL_VERSIONS:
        return candidate
    supported = ", ".join(sorted(MODEL_VERSIONS))
    raise ValueError(
        f"Unsupported model_version={candidate!r}. Expected one of MODEL_VERSIONS keys: {supported}"
    )


def _http_status_code_from_error(exc: BaseException) -> int | None:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    if response is not None:
        response_status = getattr(response, "status_code", None)
        if isinstance(response_status, int):
            return response_status
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            candidate = error.get("code") or error.get("status")
            try:
                return int(candidate)
            except (TypeError, ValueError):
                return None
    return None


def _is_retriable_gpt_error(exc: BaseException) -> bool:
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
    message = str(exc).lower()
    if any(
        marker in message
        for marker in (
            "-4201",
            "connection reset by peer",
            "connection reset",
            "write tcp",
        )
    ):
        return True
    status_code = _http_status_code_from_error(exc)
    if status_code in RETRIABLE_STATUS_CODES:
        return True
    if isinstance(exc, requests.HTTPError):
        return False
    return False


def safe_api_call(
    fn,
    *,
    max_attempts: int,
    retry_backoff_seconds: float,
    retry_context: str,
    sleep_fn=time.sleep,
    jitter_fn=None,
):
    last_error: Exception | None = None
    if jitter_fn is None:
        jitter_fn = lambda lower, upper: random.uniform(lower, upper)
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # pragma: no cover - live backend dependent
            last_error = exc
            if attempt >= max_attempts or not _is_retriable_gpt_error(exc):
                break
            delay = min(retry_backoff_seconds * (2 ** (attempt - 1)), 8.0)
            delay += float(jitter_fn(0.0, 0.35))
            sleep_fn(delay)
    if last_error is None:
        raise RuntimeError(f"{retry_context} failed without returning or raising an exception.")
    status_code = _http_status_code_from_error(last_error)
    status_text = f" status={status_code}" if status_code is not None else ""
    raise RuntimeError(
        f"{retry_context} failed after {max_attempts} attempts{status_text}: "
        f"{type(last_error).__name__}: {last_error}"
    ) from last_error


def load_json_from_model_text(text: str) -> dict[str, Any] | list[Any] | None:
    cleaned = str(text or "").strip()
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


def model_text_to_answer_payload(text: str) -> dict[str, Any] | None:
    cleaned = _SPECIAL_TOKEN_RE.sub("", str(text or "")).strip()
    answer_match = re.search(r'"answer"\s*:\s*"([^"]*)', cleaned, re.IGNORECASE | re.DOTALL)
    if answer_match:
        answer = answer_match.group(1).strip()
    else:
        answer = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    if not answer:
        return None
    confidence = 0.0
    confidence_match = re.search(r'"confidence"\s*:\s*([0-9]*\.?[0-9]+)', cleaned, re.IGNORECASE)
    if confidence_match:
        try:
            confidence = float(confidence_match.group(1))
        except ValueError:
            confidence = 0.0
    return {
        "answer": answer,
        "confidence": confidence,
        "raw_text": str(text or ""),
        "fallback_parser": "text_answer",
    }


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
    stack = ["}" if opening == "{" else "]"]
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


class RepoGPTClient:
    """Thin wrapper over `models/api/gpt.py` with repo-local compatibility."""

    def __init__(self, config: GPTClientConfig) -> None:
        config.model_version = validate_model_version_key(config.model_version)
        self.config = config
        _install_azure_responses_compat()

    def available(self) -> bool:
        return bool(os.environ.get("API_KEY") and os.environ.get("BASE_URL"))

    @cached_property
    def _text_pool(self):  # pragma: no cover - runtime credential dependent
        with contextlib.redirect_stdout(sys.stderr):
            return MultiGPTModelPool(
                model_version=self.config.model_version,
                temp=0.1,
                max_token=self.config.max_output_tokens,
                credential_name=self.config.credential_name,
            )

    @cached_property
    def _json_pool(self):  # pragma: no cover - runtime credential dependent
        with contextlib.redirect_stdout(sys.stderr):
            return MultiGPTModelPool(
                model_version=self.config.model_version,
                temp=0.1,
                max_token=self.config.max_output_tokens,
                credential_name=self.config.credential_name,
                json_mode=True,
            )

    def metadata(self, *, fallback_used: bool = False, backend_type: str = "llm") -> dict[str, Any]:
        return {
            "backend_type": backend_type,
            "model_used": self.config.model_version,
            "deployment_name": self._deployment_name(),
            "credential_name": self.config.credential_name,
            "available": self.available(),
            "fallback_used": fallback_used,
            "max_attempts": self.config.max_attempts,
            "max_output_tokens": self.config.max_output_tokens,
            "transport": "models.api.gpt.MultiGPTModelPool",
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
                f"GPT client {self.config.model_version} is unavailable because BASE_URL / API_KEY are not set."
            )
        if json_mode:
            combined = f"{system_prompt}\n{user_text}".lower()
            if "json" not in combined:
                user_text = f"{user_text}\n\nReturn valid JSON."
        messages = self._build_messages(system_prompt=system_prompt, user_text=user_text, image_paths=image_paths or [])
        messages = self.format_messages(messages)
        pool = self._json_pool if json_mode else self._text_pool
        # Keep one shared retry policy around every active gpt.py pool call.
        def _call_pool():
            with contextlib.redirect_stdout(sys.stderr):
                return pool(messages, max_output_tokens=max_output_tokens or self.config.max_output_tokens)

        response = safe_api_call(
            _call_pool,
            max_attempts=self.config.max_attempts,
            retry_backoff_seconds=self.config.retry_backoff_seconds,
            retry_context=(
                f"GPT request model={self.config.model_version} "
                f"credential={self.config.credential_name} json_mode={json_mode}"
            ),
        )
        text = self._extract_text(response)
        if text.strip():
            return text
        raise RuntimeError(
            f"GPT request model={self.config.model_version} credential={self.config.credential_name} returned empty text."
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
        last_text = ""
        for attempt in range(1, attempts + 1):
            text = self.generate_text(
                system_prompt=system_prompt,
                user_text=prompt,
                image_paths=image_paths,
                json_mode=True,
                max_output_tokens=max_output_tokens,
            )
            last_text = text
            parsed = load_json_from_model_text(text)
            if parsed is not None:
                return parsed
            prompt = (
                f"{user_text}\n\nReturn only one valid JSON object. "
                "Do not wrap the JSON in markdown or explanatory prose."
            )
            if attempt < attempts:
                delay = min(self.config.retry_backoff_seconds * (2 ** (attempt - 1)), 8.0)
                time.sleep(delay + random.uniform(0.0, 0.35))
        return model_text_to_answer_payload(last_text)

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
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
        ]
        
    def format_messages(self, messages):
        if "gpt" not in str(self.config.model_version):
            return messages
        new_messages = messages.copy()
        for message in new_messages:
            for content in message["content"]:
                if content["type"] == "text":
                    content["type"] = "input_text"
                elif content["type"] == "image_url":
                    content["type"] = "input_image"
                    content["image_url"] = content["image_url"]["url"]
                else:
                    raise NotImplementedError
        return new_messages

    def _deployment_name(self) -> str:
        try:
            return MODEL_VERSIONS[self.config.model_version]
        except KeyError as exc:
            raise RuntimeError(f"Unknown GPT model version: {self.config.model_version}") from exc

    def _extract_text(self, response: dict[str, Any]) -> str:
        return extract_text_from_response(self.config.model_version, response)
