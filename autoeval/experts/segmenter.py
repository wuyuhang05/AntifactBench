from __future__ import annotations

import importlib
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from PIL import Image

from autoeval.common.image_ops import load_image, save_temp_image
from autoeval.experts.base import ExpertOutcome, VisualExpertSpec, dedupe_regions, normalize_bbox
from autoeval.experts.fallback_gpt_expert import GPTFallbackVisionExpert
from autoeval.stage1.schemas import SegmentPointPlan, normalize_sam_mode


def _xyxy_to_cxcywh(bbox: list[float]) -> list[float]:
    x1, y1, x2, y2 = bbox
    width = max(1e-6, x2 - x1)
    height = max(1e-6, y2 - y1)
    return [x1 + width / 2.0, y1 + height / 2.0, width, height]


def _xyxy_absolute_to_normalized(bbox: Any, image_size: tuple[int, int]) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    image_width, image_height = image_size
    if image_width <= 0 or image_height <= 0:
        return None
    try:
        x1, y1, x2, y2 = [float(value) for value in bbox]
    except (TypeError, ValueError):
        return None
    normalized = [
        x1 / float(image_width),
        y1 / float(image_height),
        x2 / float(image_width),
        y2 / float(image_height),
    ]
    return normalize_bbox(normalized)


def _bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = max(1e-6, area_a + area_b - inter)
    return inter / union


def _tensor_to_list(value: Any) -> list[Any]:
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


def _save_mask(mask_data: Any, *, directory: str | Path | None = None) -> str | None:
    if mask_data is None:
        return None
    if hasattr(mask_data, "detach"):
        mask_data = mask_data.detach()
    if hasattr(mask_data, "cpu"):
        mask_data = mask_data.cpu()
    if hasattr(mask_data, "numpy"):
        mask_data = mask_data.numpy()
    if mask_data is None:
        return None
    if isinstance(mask_data, list):
        try:
            import numpy as np

            mask_data = np.array(mask_data)
        except Exception:
            return None
    while hasattr(mask_data, "ndim") and getattr(mask_data, "ndim", 0) > 2:
        mask_data = mask_data[0]
    try:
        mask_image = Image.fromarray((mask_data > 0).astype("uint8") * 255, mode="L")
    except Exception:
        return None
    return save_temp_image(mask_image, suffix=".png", directory=directory, prefix="mask_")


class SegmenterExpert:
    expert_name = "segmenter"
    controller_kind = "segmenter"
    expert_aliases: tuple[str, ...] = ()

    def __init__(self, fallback_expert: GPTFallbackVisionExpert) -> None:
        self.fallback_expert = fallback_expert

    @classmethod
    def planner_card(cls) -> str:
        return (
            "Expert: `segmenter`\n"
            "Class: `SegmenterExpert`\n"
            "Role: refine or prune already localized coarse regions.\n"
            "Best for: tightening boxes before crop or geometry checks when no real segmenter is available.\n"
            "Inputs: `region_ids`, `max_regions`, and an optional short `label_hint`.\n"
            "Output: refined candidate regions, usually boxes and coarse confidence.\n"
            "Do not use for: semantic truth judgments or open-ended search from long captions."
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

    def refine(
        self,
        *,
        image_path: str,
        candidate_regions: list[dict],
        max_regions: int,
        label_hint: str = "",
        sam_mode: str = "box",
        point_plan: SegmentPointPlan | None = None,
        artifact_dir: str | Path | None = None,
    ) -> ExpertOutcome:
        del image_path, candidate_regions, max_regions, label_hint, sam_mode, point_plan, artifact_dir
        raise RuntimeError(
            "Generic SegmenterExpert is disabled. The holistic pipeline requires the real SAM3 backend."
        )


class SAM3(SegmenterExpert):
    expert_name = "sam3"
    expert_aliases = ("segmenter",)
    _MODULE_CACHE: dict[str, dict[str, Any]] = {}
    _MODEL_CACHE: dict[tuple[str, str, str, bool], Any] = {}
    _CACHE_LOCK = threading.Lock()
    _INFERENCE_LOCKS: dict[tuple[str, str, str, bool], threading.Lock] = {}

    def __init__(
        self,
        fallback_expert: GPTFallbackVisionExpert,
        *,
        sam3_repo_path: str,
        checkpoint_path: str | None = None,
        device: str = "cuda",
        confidence_threshold: float = 0.5,
        max_masks_per_seed: int = 1,
        load_from_hf: bool = False,
    ) -> None:
        super().__init__(fallback_expert)
        self.sam3_repo_path = str(sam3_repo_path)
        self.checkpoint_path = str(checkpoint_path) if checkpoint_path else ""
        self.device = device
        self.confidence_threshold = float(confidence_threshold)
        self.max_masks_per_seed = max(1, int(max_masks_per_seed))
        self.load_from_hf = bool(load_from_hf)
        self._processor: Any | None = None
        self._load_error: str = ""
        self._runtime_key = (
            self.sam3_repo_path,
            self.checkpoint_path,
            self.device,
            self.load_from_hf,
        )

    @classmethod
    def planner_card(cls) -> str:
        return (
            "Expert: `sam3`\n"
            "Class: `SAM3`\n"
            "Role: open-vocabulary segmentation using short concept prompts and geometric prompts.\n"
            "Best for: refining coarse grounding regions into fine-grained masks before crop-level semantic checks.\n"
            "Inputs: existing `region_ids`, optional short `label_hint`, `sam_mode=box|point|box_plus_point`, and an optional structured `point_plan`.\n"
            "Default to `sam_mode=box` after grounding. Use `point` only as a bounded refinement/recovery path for very small, thin, local, or hard-to-name targets. "
            "Use `box_plus_point` when a coarse seed already exists but the target must be separated from adjacent structure.\n"
            "Point prompts are crop-internal normalized coordinates relative to one seed region and should stay sparse.\n"
            "Output: mask-first refined regions with `mask_path` and confidence/score. Treat SAM3 as a mask source, not a new geometry-box source.\n"
            "Do not use for: long-sentence prompts, VQA, geometry-only reasoning, or final semantic truth judgments."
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
        sam3_repo_path: str,
        checkpoint_path: str | None = None,
        load_from_hf: bool = False,
    ) -> tuple[bool, str]:
        repo_path = Path(sam3_repo_path)
        if not repo_path.exists():
            return False, f"SAM3 repo path does not exist: {repo_path}"
        if checkpoint_path:
            checkpoint = Path(checkpoint_path)
            if not checkpoint.exists():
                return False, f"SAM3 checkpoint path does not exist: {checkpoint}"
        elif not load_from_hf:
            return False, "SAM3 checkpoint path is missing and load_from_hf is disabled."
        expected_files = [
            repo_path / "sam3" / "model_builder.py",
            repo_path / "sam3" / "model" / "sam3_image_processor.py",
        ]
        missing_files = [str(path) for path in expected_files if not path.exists()]
        if missing_files:
            return False, f"SAM3 repo is missing required files: {missing_files}"
        return True, ""

    def refine(
        self,
        *,
        image_path: str,
        candidate_regions: list[dict],
        max_regions: int,
        label_hint: str = "",
        sam_mode: str = "box",
        point_plan: SegmentPointPlan | None = None,
        artifact_dir: str | Path | None = None,
    ) -> ExpertOutcome:
        sam_mode = normalize_sam_mode(sam_mode)
        if sam_mode == "point":
            return self.segment_from_points(
                image_path=image_path,
                candidate_regions=candidate_regions,
                max_regions=max_regions,
                label_hint=label_hint,
                point_plan=point_plan,
                artifact_dir=artifact_dir,
            )
        if sam_mode == "box_plus_point":
            return self.segment_from_box_and_points(
                image_path=image_path,
                candidate_regions=candidate_regions,
                max_regions=max_regions,
                label_hint=label_hint,
                point_plan=point_plan,
                artifact_dir=artifact_dir,
            )
        return self.segment_from_box(
            image_path=image_path,
            candidate_regions=candidate_regions,
            max_regions=max_regions,
            label_hint=label_hint,
            artifact_dir=artifact_dir,
        )

    def segment_from_box(
        self,
        *,
        image_path: str,
        candidate_regions: list[dict],
        max_regions: int,
        label_hint: str = "",
        artifact_dir: str | Path | None = None,
    ) -> ExpertOutcome:
        return self._segment_with_prompts(
            image_path=image_path,
            candidate_regions=candidate_regions,
            max_regions=max_regions,
            label_hint=label_hint,
            sam_mode="box",
            point_plan=None,
            artifact_dir=artifact_dir,
        )

    def segment_from_points(
        self,
        *,
        image_path: str,
        candidate_regions: list[dict],
        max_regions: int,
        label_hint: str = "",
        point_plan: SegmentPointPlan | None = None,
        artifact_dir: str | Path | None = None,
    ) -> ExpertOutcome:
        return self._segment_with_prompts(
            image_path=image_path,
            candidate_regions=candidate_regions,
            max_regions=max_regions,
            label_hint=label_hint,
            sam_mode="point",
            point_plan=point_plan,
            artifact_dir=artifact_dir,
        )

    def segment_from_box_and_points(
        self,
        *,
        image_path: str,
        candidate_regions: list[dict],
        max_regions: int,
        label_hint: str = "",
        point_plan: SegmentPointPlan | None = None,
        artifact_dir: str | Path | None = None,
    ) -> ExpertOutcome:
        return self._segment_with_prompts(
            image_path=image_path,
            candidate_regions=candidate_regions,
            max_regions=max_regions,
            label_hint=label_hint,
            sam_mode="box_plus_point",
            point_plan=point_plan,
            artifact_dir=artifact_dir,
        )

    def _segment_with_prompts(
        self,
        *,
        image_path: str,
        candidate_regions: list[dict],
        max_regions: int,
        label_hint: str,
        sam_mode: str,
        point_plan: SegmentPointPlan | None,
        artifact_dir: str | Path | None,
    ) -> ExpertOutcome:
        if not candidate_regions:
            return ExpertOutcome(
                status="skipped",
                verdict="not_applicable",
                confidence=0.0,
                summary="No candidate regions were available for SAM3 refinement.",
                raw_output={"sam_mode": sam_mode},
                backend=self._backend(mode="skipped"),
            )
        if sam_mode in {"point", "box_plus_point"} and point_plan is None:
            return self._error_outcome(
                reason="SAM3 point prompting requires a structured point_plan.",
                candidate_regions=candidate_regions,
                label_hint=label_hint,
                sam_mode=sam_mode,
                point_plan=point_plan,
            )

        try:
            processor = self._ensure_processor()
        except Exception as exc:
            return self._error_outcome(
                reason=f"SAM3 could not initialize: {exc}",
                candidate_regions=candidate_regions,
                label_hint=label_hint,
                sam_mode=sam_mode,
                point_plan=point_plan,
            )

        image = load_image(image_path)
        refined_regions: list[dict[str, Any]] = []
        raw_predictions: list[dict[str, Any]] = []
        try:
            with self._inference_lock():
                with self._device_context():
                    inference_state = processor.set_image(image)
                    for seed_index, seed in enumerate(candidate_regions[:max_regions], start=1):
                        seed_bbox = self._seed_prompt_bbox(seed=seed, image_size=image.size)
                        if seed_bbox is None:
                            continue
                        processor.reset_all_prompts(inference_state)
                        if label_hint:
                            processor.set_text_prompt(prompt=label_hint, state=inference_state)
                        if sam_mode in {"box", "box_plus_point"}:
                            processor.add_geometric_prompt(box=_xyxy_to_cxcywh(seed_bbox), label=True, state=inference_state)
                        prompt_debug = self._apply_point_prompt(
                            processor=processor,
                            inference_state=inference_state,
                            seed_bbox=seed_bbox,
                            point_plan=point_plan,
                            sam_mode=sam_mode,
                        )
                        boxes = _tensor_to_list(inference_state.get("boxes"))
                        masks = _tensor_to_list(inference_state.get("masks"))
                        scores = _tensor_to_list(inference_state.get("scores"))
                        candidates_for_seed, prediction_debug = self._convert_predictions_with_debug(
                            seed=seed,
                            seed_index=seed_index,
                            image=image,
                            boxes=boxes,
                            masks=masks,
                            scores=scores,
                            label_hint=label_hint,
                            artifact_dir=artifact_dir,
                            sam_mode=sam_mode,
                            prompt_debug=prompt_debug,
                        )
                        raw_predictions.append(
                            {
                                "seed_index": seed_index,
                                "seed_bbox": seed_bbox,
                                "candidate_count": prediction_debug.get("candidate_count", len(candidates_for_seed)),
                                "prompt_debug": prompt_debug,
                                "candidates": prediction_debug.get("candidates", []),
                                "selected_candidate_indices": prediction_debug.get("selected_candidate_indices", []),
                            }
                        )
                        refined_regions.extend(candidates_for_seed[: self.max_masks_per_seed])
        except Exception as exc:
            return self._error_outcome(
                reason=f"SAM3 inference failed: {exc}",
                candidate_regions=candidate_regions,
                label_hint=label_hint,
                sam_mode=sam_mode,
                point_plan=point_plan,
            )

        refined = dedupe_regions(refined_regions, limit=max_regions)
        if not refined:
            return self._error_outcome(
                reason="SAM3 returned no usable refined regions.",
                candidate_regions=candidate_regions,
                label_hint=label_hint,
                sam_mode=sam_mode,
                point_plan=point_plan,
            )

        summary = f"SAM3 refined {len(refined)} region(s) with mask-aware outputs using {sam_mode} prompting."
        confidence = max(float(region.get("confidence", 0.0)) for region in refined)
        return ExpertOutcome(
            status="ok",
            verdict="proposed",
            confidence=confidence,
            summary=summary,
            candidate_regions=refined,
            raw_output={
                "label_hint": label_hint,
                "sam_mode": sam_mode,
                "point_plan": self._point_plan_debug(point_plan),
                "predictions": raw_predictions,
            },
            backend=self._backend(mode=sam_mode),
        )

    def _ensure_processor(self) -> Any:
        if self._processor is not None:
            return self._processor

        modules = self._load_sam3_modules()
        processor_cls = modules["Sam3Processor"]
        model = self._ensure_model(modules)
        with self._device_context():
            self._processor = processor_cls(
                model,
                device=self.device,
                confidence_threshold=self.confidence_threshold,
            )
        return self._processor

    def _load_sam3_modules(self) -> dict[str, Any]:
        repo_path = Path(self.sam3_repo_path)
        if not repo_path.exists():
            raise FileNotFoundError(f"SAM3 repo path does not exist: {repo_path}")
        with self._CACHE_LOCK:
            cached = self._MODULE_CACHE.get(self.sam3_repo_path)
            if cached is not None:
                return cached
        repo_path_str = str(repo_path)
        if repo_path_str not in sys.path:
            sys.path.insert(0, repo_path_str)
        try:
            model_builder = importlib.import_module("sam3.model_builder")
            processor_module = importlib.import_module("sam3.model.sam3_image_processor")
        except Exception as exc:
            self._load_error = str(exc)
            raise RuntimeError(f"Could not import local SAM3 modules: {exc}") from exc
        modules = {
            "build_sam3_image_model": getattr(model_builder, "build_sam3_image_model"),
            "Sam3Processor": getattr(processor_module, "Sam3Processor"),
        }
        with self._CACHE_LOCK:
            self._MODULE_CACHE[self.sam3_repo_path] = modules
        return modules

    def _ensure_model(self, modules: dict[str, Any]) -> Any:
        with self._CACHE_LOCK:
            model = self._MODEL_CACHE.get(self._runtime_key)
            if model is None:
                build_model = modules["build_sam3_image_model"]
                build_device = self.device
                if isinstance(build_device, str) and build_device.startswith("cuda:"):
                    build_device = "cuda"
                with self._device_context():
                    model = build_model(
                        checkpoint_path=self.checkpoint_path or None,
                        device=build_device,
                        load_from_HF=self.load_from_hf,
                    )
                    if hasattr(model, "to"):
                        model = model.to(device=self.device)
                    if hasattr(model, "eval"):
                        model.eval()
                self._MODEL_CACHE[self._runtime_key] = model
                self._INFERENCE_LOCKS.setdefault(self._runtime_key, threading.Lock())
        return model

    def _inference_lock(self) -> threading.Lock:
        with self._CACHE_LOCK:
            return self._INFERENCE_LOCKS.setdefault(self._runtime_key, threading.Lock())

    def _device_context(self):
        if not isinstance(self.device, str) or not self.device.startswith("cuda"):
            return nullcontext()
        return self._torch().cuda.device(self.device)

    @staticmethod
    def _torch():
        import torch

        return torch

    def _seed_prompt_bbox(self, *, seed: dict[str, Any], image_size: tuple[int, int]) -> list[float] | None:
        bbox = normalize_bbox(seed.get("bbox"))
        if bbox is not None:
            return bbox
        mask_path = str(seed.get("mask_path", "")).strip()
        if not mask_path:
            return None
        try:
            mask = Image.open(mask_path).convert("L")
        except Exception:
            return None
        if mask.size != image_size:
            mask = mask.resize(image_size, Image.NEAREST)
        mask_box = mask.getbbox()
        if mask_box is None:
            return None
        image_width, image_height = image_size
        return normalize_bbox(
            [
                float(mask_box[0]) / float(image_width),
                float(mask_box[1]) / float(image_height),
                float(mask_box[2]) / float(image_width),
                float(mask_box[3]) / float(image_height),
            ]
        )

    def _apply_point_prompt(
        self,
        *,
        processor: Any,
        inference_state: dict[str, Any],
        seed_bbox: list[float],
        point_plan: SegmentPointPlan | None,
        sam_mode: str,
    ) -> dict[str, Any] | None:
        if sam_mode not in {"point", "box_plus_point"} or point_plan is None:
            return None
        if "language_features" not in inference_state.get("backbone_out", {}):
            dummy_text_outputs = processor.model.backbone.forward_text(["visual"], device=self.device)
            inference_state["backbone_out"].update(dummy_text_outputs)
        if "geometric_prompt" not in inference_state:
            inference_state["geometric_prompt"] = processor.model._get_dummy_prompt()
        crop_positive = point_plan.positive_points[:1]
        crop_negative = point_plan.negative_points[:1]
        point_coords: list[list[float]] = []
        point_labels: list[int] = []
        for point in crop_positive:
            point_coords.append(self._crop_norm_to_image_norm(point=point, seed_bbox=seed_bbox))
            point_labels.append(1)
        for point in crop_negative:
            point_coords.append(self._crop_norm_to_image_norm(point=point, seed_bbox=seed_bbox))
            point_labels.append(0)
        if not point_coords:
            return None
        torch_mod = self._torch()
        points_tensor = torch_mod.tensor(point_coords, device=self.device, dtype=torch_mod.float32).view(len(point_coords), 1, 2)
        labels_tensor = torch_mod.tensor(point_labels, device=self.device, dtype=torch_mod.long).view(len(point_labels), 1)
        inference_state["geometric_prompt"].append_points(points_tensor, labels_tensor)
        return {
            "sam_mode": sam_mode,
            "point_space": point_plan.point_space,
            "positive_points": crop_positive,
            "negative_points": crop_negative,
            "image_norm_points": point_coords,
            "why_point_mode": point_plan.why_point_mode,
        }

    def _crop_norm_to_image_norm(self, *, point: list[float], seed_bbox: list[float]) -> list[float]:
        x1, y1, x2, y2 = seed_bbox
        width = max(1e-6, x2 - x1)
        height = max(1e-6, y2 - y1)
        px = max(0.0, min(1.0, float(point[0])))
        py = max(0.0, min(1.0, float(point[1])))
        return [
            max(0.0, min(1.0, x1 + (px * width))),
            max(0.0, min(1.0, y1 + (py * height))),
        ]

    def _point_plan_debug(self, point_plan: SegmentPointPlan | None) -> dict[str, Any] | None:
        if point_plan is None:
            return None
        return {
            "positive_points": point_plan.positive_points,
            "negative_points": point_plan.negative_points,
            "point_space": point_plan.point_space,
            "why_point_mode": point_plan.why_point_mode,
        }

    def _convert_predictions(
        self,
        *,
        seed: dict[str, Any],
        seed_index: int,
        image: Image.Image,
        boxes: list[Any],
        masks: list[Any],
        scores: list[Any],
        label_hint: str,
        artifact_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        regions, _ = self._convert_predictions_with_debug(
            seed=seed,
            seed_index=seed_index,
            image=image,
            boxes=boxes,
            masks=masks,
            scores=scores,
            label_hint=label_hint,
            artifact_dir=artifact_dir,
            sam_mode="box",
            prompt_debug=None,
        )
        return regions

    def _convert_predictions_with_debug(
        self,
        *,
        seed: dict[str, Any],
        seed_index: int,
        image: Image.Image,
        boxes: list[Any],
        masks: list[Any],
        scores: list[Any],
        label_hint: str,
        artifact_dir: str | Path | None,
        sam_mode: str,
        prompt_debug: dict[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        seed_bbox = self._seed_prompt_bbox(seed=seed, image_size=image.size)
        if seed_bbox is None:
            return [], {"candidate_count": 0, "selected_candidate_indices": [], "candidates": []}

        converted: list[tuple[float, dict[str, Any]]] = []
        debug_candidates: list[dict[str, Any]] = []
        image_size = image.size
        for index, box in enumerate(boxes):
            normalized_box = _xyxy_absolute_to_normalized(box, image_size)
            if normalized_box is None:
                continue
            try:
                score = float(scores[index]) if index < len(scores) else 0.0
            except (TypeError, ValueError):
                score = 0.0
            iou = _bbox_iou(seed_bbox, normalized_box)
            ranking_score = (0.65 * score) + (0.35 * iou)
            mask_path = _save_mask(masks[index], directory=artifact_dir) if index < len(masks) else None
            if not mask_path:
                continue
            debug_candidates.append(
                {
                    "candidate_index": index,
                    "bbox": normalized_box,
                    "score": max(0.0, min(1.0, score)),
                    "ranking_score": max(0.0, min(1.0, ranking_score)),
                    "mask_path": mask_path,
                }
            )
            converted.append(
                (
                    ranking_score,
                    {
                        "confidence": max(0.0, min(1.0, score)),
                        "label": label_hint or str(seed.get("label", "")),
                        "role": str(seed.get("role", "target") or "target"),
                        "rationale": f"SAM3 refined seed region {seed_index} using {sam_mode} prompting.",
                        "mask_path": mask_path,
                        "mask_format": "png_binary",
                        "mask_score": max(0.0, min(1.0, score)),
                    },
                )
            )
        converted.sort(key=lambda item: item[0], reverse=True)
        selected = [item[1] for item in converted[: self.max_masks_per_seed]]
        selected_indices: list[int] = []
        selected_paths = {item.get("mask_path") for item in selected}
        for candidate in debug_candidates:
            if candidate.get("mask_path") in selected_paths:
                selected_indices.append(int(candidate["candidate_index"]))
        return selected, {
            "candidate_count": len(debug_candidates),
            "selected_candidate_indices": selected_indices,
            "candidates": debug_candidates,
            "prompt_debug": prompt_debug or {},
        }

    def _error_outcome(
        self,
        *,
        reason: str,
        candidate_regions: list[dict],
        label_hint: str,
        sam_mode: str = "box",
        point_plan: SegmentPointPlan | None = None,
    ) -> ExpertOutcome:
        return ExpertOutcome(
            status="error",
            verdict="uncertain",
            confidence=0.0,
            summary=reason,
            raw_output={
                "sam3_error": reason,
                "candidate_regions": candidate_regions,
                "label_hint": label_hint,
                "sam_mode": sam_mode,
                "point_plan": self._point_plan_debug(point_plan),
            },
            backend=self._backend(mode=sam_mode if sam_mode else "error"),
        )

    def _backend(self, *, mode: str) -> dict[str, Any]:
        return {
            "backend_type": "expert:sam3",
            "expert_name": self.expert_name,
            "fallback_used": False,
            "real_backend": True,
            "mode": mode,
            "repo_path": self.sam3_repo_path,
            "checkpoint_path": self.checkpoint_path,
            "load_from_hf": self.load_from_hf,
            "device": self.device,
        }
