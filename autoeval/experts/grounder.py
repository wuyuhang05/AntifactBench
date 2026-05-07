from __future__ import annotations

import threading
from typing import Any

from autoeval.common.image_ops import load_image
from autoeval.experts.base import ExpertOutcome, VisualExpertSpec, dedupe_regions, normalize_bbox
from autoeval.experts.fallback_gpt_expert import GPTFallbackVisionExpert


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, list):
        return value
    return []


def _xyxy_absolute_to_normalized(bbox: Any, image_size: tuple[int, int]) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    width, height = image_size
    if width <= 0 or height <= 0:
        return None
    try:
        x1, y1, x2, y2 = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return None
    return normalize_bbox([x1 / width, y1 / height, x2 / width, y2 / height])


class GrounderExpert:
    expert_name = "grounder"
    controller_kind = "grounder"
    expert_aliases: tuple[str, ...] = ()

    def __init__(self, fallback_expert: GPTFallbackVisionExpert) -> None:
        self.fallback_expert = fallback_expert

    @classmethod
    def planner_card(cls) -> str:
        return (
            "Expert: `grounder`\n"
            "Class: `GrounderExpert`\n"
            "Role: propose coarse candidate regions for a short grounding-friendly concept phrase.\n"
            "Best for: finding objects, parts, silhouettes, symbols, and relation endpoints before stricter checks.\n"
            "Inputs: `query_phrase` must be a short word or noun phrase, plus `role` and `max_regions`.\n"
            "Output: normalized candidate boxes with confidence and short rationale.\n"
            "Do not use for: semantic truth judgments, long sentences, VQA-style questions, or final verification."
        )

    def expert_spec(self) -> VisualExpertSpec:
        return VisualExpertSpec(
            expert_name=self.expert_name,
            class_name=self.__class__.__name__,
            controller_kind=self.controller_kind,
            planner_card=self.planner_card(),
            real_backend=False,
            aliases=self.expert_aliases,
        )

    def ground(
        self,
        *,
        image_path: str,
        query_phrase: str,
        role: str,
        max_regions: int,
        target_summary: str = "",
    ) -> ExpertOutcome:
        raise RuntimeError(
            "Generic GrounderExpert is disabled. The holistic pipeline requires the real GroundingDINO backend."
        )


class GroundingDINO(GrounderExpert):
    expert_name = "groundingdino"
    expert_aliases = ("grounder",)
    _RUNTIME_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}
    _CACHE_LOCK = threading.Lock()
    _INFERENCE_LOCKS: dict[tuple[str, str], threading.Lock] = {}

    def __init__(
        self,
        fallback_expert: GPTFallbackVisionExpert,
        *,
        model_id: str = "IDEA-Research/grounding-dino-base",
        device: str = "cuda",
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ) -> None:
        super().__init__(fallback_expert)
        self.model_id = str(model_id)
        self.device = device
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self._processor: Any | None = None
        self._model: Any | None = None
        self._runtime_key = (self.model_id, self.device)

    @classmethod
    def planner_card(cls) -> str:
        return (
            "Expert: `groundingdino`\n"
            "Class: `GroundingDINO`\n"
            "Role: open-set grounding model for coarse box proposals from a short concept phrase.\n"
            "Best for: localizing objects, parts, symbols, and relation endpoints before segmentation or crop inspection.\n"
            "Inputs: a short `query_phrase`; the system will convert it to the GroundingDINO caption format like `left paw .`.\n"
            "Output: scored candidate boxes and matched phrases.\n"
            "Do not use for: long captions, VQA-style questions, semantic truth judgments, or final verification."
        )

    def expert_spec(self) -> VisualExpertSpec:
        return VisualExpertSpec(
            expert_name=self.expert_name,
            class_name=self.__class__.__name__,
            controller_kind=self.controller_kind,
            planner_card=self.planner_card(),
            real_backend=True,
            aliases=self.expert_aliases,
        )

    @classmethod
    def is_configured(
        cls,
        *,
        model_id: str,
    ) -> tuple[bool, str]:
        if not str(model_id).strip():
            return False, "GroundingDINO model_id is missing."
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            _ = AutoProcessor
            _ = AutoModelForZeroShotObjectDetection
        except Exception as exc:
            return False, f"GroundingDINO transformers support is unavailable: {exc}"
        return True, ""

    def ground(
        self,
        *,
        image_path: str,
        query_phrase: str,
        role: str,
        max_regions: int,
        target_summary: str = "",
    ) -> ExpertOutcome:
        try:
            processor, model = self._ensure_runtime()
            image = load_image(image_path)
            caption = self._format_caption(query_phrase)
            with self._inference_lock():
                inputs = processor(images=image, text=caption, return_tensors="pt").to(self.device)
                with self._torch().no_grad():
                    outputs = model(**inputs)
                results = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    self.box_threshold,
                    self.text_threshold,
                    [image.size[::-1]],
                )
            result = results[0] if results else {}
            candidates = self._convert_predictions(
                boxes=_to_list(result.get("boxes")),
                logits=_to_list(result.get("scores")),
                phrases=_to_list(result.get("labels")),
                image_size=image.size,
                role=role,
                fallback_label=query_phrase,
                max_regions=max_regions,
            )
            if not candidates:
                return ExpertOutcome(
                    status="ok",
                    verdict="uncertain",
                    confidence=0.2,
                    summary="GroundingDINO returned no usable candidate boxes.",
                    raw_output={"query_phrase": query_phrase, "target_summary": target_summary},
                    backend=self._backend(mode="groundingdino"),
                )
            return ExpertOutcome(
                status="ok",
                verdict="proposed",
                confidence=max(float(region.get("confidence", 0.0)) for region in candidates),
                summary=f"GroundingDINO proposed {len(candidates)} candidate region(s).",
                candidate_regions=candidates,
                raw_output={"caption": caption, "query_phrase": query_phrase, "target_summary": target_summary},
                backend=self._backend(mode="groundingdino"),
            )
        except Exception as exc:
            return ExpertOutcome(
                status="error",
                verdict="uncertain",
                confidence=0.0,
                summary=f"GroundingDINO failed: {exc}",
                raw_output={
                    "groundingdino_error": str(exc),
                    "query_phrase": query_phrase,
                    "role": role,
                    "target_summary": target_summary,
                },
                backend=self._backend(mode="error"),
            )

    def _ensure_runtime(self) -> tuple[Any, Any]:
        if self._processor is not None and self._model is not None:
            return self._processor, self._model
        with self._CACHE_LOCK:
            runtime = self._RUNTIME_CACHE.get(self._runtime_key)
            if runtime is None:
                from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

                runtime = (
                    AutoProcessor.from_pretrained(self.model_id),
                    AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(self.device),
                )
                self._RUNTIME_CACHE[self._runtime_key] = runtime
                self._INFERENCE_LOCKS.setdefault(self._runtime_key, threading.Lock())
        self._processor, self._model = runtime
        return self._processor, self._model

    def _inference_lock(self) -> threading.Lock:
        with self._CACHE_LOCK:
            return self._INFERENCE_LOCKS.setdefault(self._runtime_key, threading.Lock())

    def _format_caption(self, query_phrase: str) -> str:
        phrase = " ".join(str(query_phrase).lower().split())
        if not phrase:
            raise ValueError("GroundingDINO requires a non-empty short query phrase.")
        if not phrase.endswith("."):
            phrase = f"{phrase} ."
        return phrase

    def _convert_predictions(
        self,
        *,
        boxes: list[Any],
        logits: list[Any],
        phrases: list[Any],
        image_size: tuple[int, int],
        role: str,
        fallback_label: str,
        max_regions: int,
    ) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for index, box in enumerate(boxes):
            normalized_bbox = _xyxy_absolute_to_normalized(box, image_size)
            if normalized_bbox is None:
                continue
            try:
                confidence = float(logits[index]) if index < len(logits) else 0.0
            except (TypeError, ValueError):
                confidence = 0.0
            label = str(phrases[index]) if index < len(phrases) and phrases[index] is not None else fallback_label
            candidates.append(
                {
                    "bbox": normalized_bbox,
                    "confidence": max(0.0, min(1.0, confidence)),
                    "label": label,
                    "role": role,
                    "rationale": "GroundingDINO candidate box from Hugging Face grounding inference.",
                }
            )
        candidates.sort(key=lambda item: float(item.get("confidence", 0.0)), reverse=True)
        return dedupe_regions(candidates, limit=max_regions)

    def _backend(self, *, mode: str) -> dict[str, Any]:
        return {
            "backend_type": "expert:groundingdino",
            "expert_name": self.expert_name,
            "fallback_used": False,
            "real_backend": True,
            "mode": mode,
            "model_id": self.model_id,
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
            "device": self.device,
        }

    def _torch(self):
        import torch

        return torch
