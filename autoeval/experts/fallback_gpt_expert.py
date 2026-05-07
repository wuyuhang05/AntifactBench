from __future__ import annotations

from typing import Any

from autoeval.llm.gpt_client import RepoGPTClient


class GPTFallbackVisionExpert:
    def __init__(self, client: RepoGPTClient) -> None:
        self.client = client

    def run_json(
        self,
        *,
        expert_name: str,
        system_prompt: str,
        user_text: str,
        image_paths: list[str],
        max_output_tokens: int,
    ) -> tuple[dict[str, Any] | list[Any] | None, dict[str, Any]]:
        if not self.client.available():
            raise RuntimeError(
                f"{expert_name} needs model-backed visual expert credentials but they are unavailable."
            )
        payload = self.client.generate_json(
            system_prompt=system_prompt,
            user_text=user_text,
            image_paths=image_paths,
            max_output_tokens=max_output_tokens,
        )
        return payload, self._backend(expert_name=expert_name, mode="vision_llm")

    def _backend(self, *, expert_name: str, mode: str) -> dict[str, Any]:
        metadata = self.client.metadata(fallback_used=False, backend_type=f"expert:{expert_name}")
        metadata["expert_name"] = expert_name
        metadata["mode"] = mode
        metadata["real_backend"] = True
        return metadata
