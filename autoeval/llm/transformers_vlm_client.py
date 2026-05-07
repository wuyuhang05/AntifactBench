from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autoeval.llm.openai_compat_client import load_json_from_model_text, model_text_to_answer_payload


@dataclass
class TransformersVLMClientConfig:
    model_id: str
    device: str = "cuda:0"
    cache_dir: str | None = None
    dtype: str = "bfloat16"
    max_output_tokens: int = 800
    max_attempts: int = 3
    retry_backoff_seconds: float = 1.0
    disable_thinking: bool = True
    local_files_only: bool = False
    trust_remote_code: bool = True


class TransformersVLMClient:
    """Local Transformers client for chat-template based image-text-to-text VLMs."""

    def __init__(self, config: TransformersVLMClientConfig) -> None:
        self.config = config
        self._model = None
        self._processor = None

    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers
        except Exception:
            return False
        return hasattr(transformers, "AutoModelForImageTextToText")

    def metadata(self) -> dict[str, Any]:
        return {
            "backend_type": "transformers_vlm",
            "model_used": self.config.model_id,
            "deployment_name": self.config.model_id,
            "device": self.config.device,
            "cache_dir": self.config.cache_dir,
            "dtype": self.config.dtype,
            "available": self.available(),
            "max_attempts": self.config.max_attempts,
            "max_output_tokens": self.config.max_output_tokens,
            "disable_thinking": self.config.disable_thinking,
            "local_files_only": self.config.local_files_only,
            "transport": "transformers.AutoModelForImageTextToText.generate",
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
                "Transformers VLM client is unavailable. It requires transformers with "
                "AutoModelForImageTextToText and a compatible torch install."
            )
        prompt = user_text
        if json_mode:
            prompt = (
                f"{user_text}\n\n"
                "Return only one valid JSON object. Do not include markdown, prose, or reasoning."
            )
        messages = self._build_messages(system_prompt=system_prompt, user_text=prompt, image_paths=image_paths or [])
        return self._generate(messages=messages, max_new_tokens=max_output_tokens or self.config.max_output_tokens)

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
                f"{user_text}\n\n"
                "Your previous response was not valid JSON. Return exactly one JSON object with no "
                "markdown, no <think> block, and no explanatory text."
            )
            if attempt < attempts:
                delay = min(self.config.retry_backoff_seconds * (2 ** (attempt - 1)), 8.0)
                time.sleep(delay + random.uniform(0.0, 0.35))
        return model_text_to_answer_payload(last_text)

    def _build_messages(self, *, system_prompt: str, user_text: str, image_paths: list[str]) -> list[dict[str, Any]]:
        user_content: list[dict[str, Any]] = []
        for image_path in image_paths:
            user_content.append({"type": "image", "url": str(Path(image_path).expanduser().resolve())})
        user_content.append({"type": "text", "text": user_text})
        return [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
        ]

    @property
    def processor(self):
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(
                self.config.model_id,
                cache_dir=self.config.cache_dir,
                local_files_only=self.config.local_files_only,
                trust_remote_code=self.config.trust_remote_code,
            )
        return self._processor

    @property
    def model(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForImageTextToText

            dtype = _resolve_dtype(torch, self.config.dtype)
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.config.model_id,
                torch_dtype=dtype,
                device_map={"": self.config.device},
                cache_dir=self.config.cache_dir,
                local_files_only=self.config.local_files_only,
                trust_remote_code=self.config.trust_remote_code,
            )
            self._model.eval()
        return self._model

    def _generate(self, *, messages: list[dict[str, Any]], max_new_tokens: int) -> str:
        import torch

        template_kwargs = {}
        if self.config.disable_thinking:
            template_kwargs["enable_thinking"] = False
        try:
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **template_kwargs,
            )
        except TypeError:
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
        model = self.model
        model_dtype = next(model.parameters()).dtype
        inputs = {
            key: value.to(self.config.device, dtype=model_dtype)
            if torch.is_tensor(value) and torch.is_floating_point(value)
            else value.to(self.config.device)
            if torch.is_tensor(value)
            else value
            for key, value in inputs.items()
        }
        inputs.pop("token_type_ids", None)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        generated_ids = generated_ids[0][inputs["input_ids"].shape[1] :]
        return self.processor.decode(
            generated_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )


def _resolve_dtype(torch_module, dtype: str):
    normalized = str(dtype or "auto").lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch_module.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch_module.float16
    if normalized in {"fp32", "float32"}:
        return torch_module.float32
    return "auto"
