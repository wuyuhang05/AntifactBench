from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autoeval.llm.openai_compat_client import load_json_from_model_text, model_text_to_answer_payload


@dataclass
class TransformersGLMClientConfig:
    model_id: str = "zai-org/GLM-4.6V-Flash"
    device: str = "cuda:0"
    cache_dir: str | None = None
    dtype: str = "bfloat16"
    max_output_tokens: int = 800
    max_attempts: int = 3
    retry_backoff_seconds: float = 1.0
    disable_thinking: bool = True
    local_files_only: bool = False


class TransformersGLMClient:
    """Local Transformers client for GLM-4.5V/4.6V style vision-language models."""

    def __init__(self, config: TransformersGLMClientConfig) -> None:
        self.config = config
        self._model = None
        self._processor = None

    def available(self) -> bool:
        try:
            import torch  # noqa: F401
            import transformers
        except Exception:
            return False
        return hasattr(transformers, "Glm4vForConditionalGeneration")

    def metadata(self) -> dict[str, Any]:
        return {
            "backend_type": "transformers_glm",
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
            "transport": "transformers.Glm4vForConditionalGeneration.generate",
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
                "Transformers GLM client is unavailable. It requires transformers with "
                "Glm4vForConditionalGeneration and a CUDA-capable torch install."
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
            {"role": "system", "content": system_prompt},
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
            )
        return self._processor

    @property
    def model(self):
        if self._model is None:
            import torch
            from transformers import Glm4vForConditionalGeneration

            dtype = _resolve_dtype(torch, self.config.dtype)
            self._model = Glm4vForConditionalGeneration.from_pretrained(
                self.config.model_id,
                torch_dtype=dtype,
                device_map={"": self.config.device},
                cache_dir=self.config.cache_dir,
                local_files_only=self.config.local_files_only,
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
            try:
                inputs = self.processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            except ValueError as exc:
                if "chat template" not in str(exc).lower():
                    raise
                inputs = self._manual_processor_inputs(messages)
        except ValueError as exc:
            if "chat template" not in str(exc).lower():
                raise
            inputs = self._manual_processor_inputs(messages)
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

    def _manual_processor_inputs(self, messages: list[dict[str, Any]]):
        system_prompt = ""
        user_text = ""
        image_paths: list[str] = []
        for message in messages:
            role = str(message.get("role", ""))
            content = message.get("content", "")
            if role == "system":
                system_prompt = str(content)
                continue
            if role != "user" or not isinstance(content, list):
                continue
            for item in content:
                if not isinstance(item, dict):
                    continue
                item_type = str(item.get("type", ""))
                if item_type == "text":
                    user_text += str(item.get("text", ""))
                elif item_type == "image":
                    image_url = item.get("url") or item.get("image") or item.get("path")
                    if image_url:
                        image_paths.append(str(image_url))

        image_token = getattr(self.processor, "image_token", "<|image|>")
        prompt = (
            f"<|system|>\n{system_prompt}\n"
            f"<|user|>\n{image_token}\n{user_text}\n"
            f"<|assistant|>\n"
        )
        return self.processor(
            images=_load_images(image_paths),
            text=prompt,
            return_tensors="pt",
        )


def _load_images(image_paths: list[str]):
    from PIL import Image

    images = []
    for image_path in image_paths:
        path = str(image_path)
        if path.startswith("file://"):
            path = path[len("file://") :]
        images.append(Image.open(path).convert("RGB"))
    return images or None


def _resolve_dtype(torch_module, dtype: str):
    normalized = str(dtype or "auto").lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch_module.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch_module.float16
    if normalized in {"fp32", "float32"}:
        return torch_module.float32
    return "auto"
