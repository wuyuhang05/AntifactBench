from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from autoeval.experts.base import VisualExpertSpec
from autoeval.experts.crop_vlm import CropVLMExpert
from autoeval.experts.depth import DepthAnything3Expert
from autoeval.experts.fallback_gpt_expert import GPTFallbackVisionExpert
from autoeval.experts.geometry import GeometryExpert
from autoeval.experts.grounder import GrounderExpert, GroundingDINO
from autoeval.experts.segmenter import SAM3, SegmenterExpert
from autoeval.experts.text_exact import TextExactExpert


DEFAULT_VISUAL_EXPERT_CLASSES = (
    GroundingDINO,
    SAM3,
    CropVLMExpert,
    GeometryExpert,
    DepthAnything3Expert,
    TextExactExpert,
)


@dataclass
class VisualExpertRuntimeConfig:
    groundingdino_enabled: bool = True
    groundingdino_model_id: str = "IDEA-Research/grounding-dino-base"
    groundingdino_device: str = "cuda"
    groundingdino_box_threshold: float = 0.35
    groundingdino_text_threshold: float = 0.25
    sam3_enabled: bool = True
    sam3_repo_path: str = ""
    sam3_checkpoint_path: str = ""
    sam3_device: str = "cuda"
    sam3_confidence_threshold: float = 0.5
    sam3_max_masks_per_seed: int = 1
    sam3_load_from_hf: bool = False
    grounder_max_regions: int = 2
    segmenter_max_regions: int = 2
    crop_vlm_max_crops: int = 2
    geometry_max_regions: int = 4
    depth_anything_v3_enabled: bool = False
    depth_anything_v3_repo_path: str = ""
    depth_anything_v3_model_id: str = "depth-anything/DA3-GIANT-1.1"
    depth_anything_v3_device: str = "cuda"
    depth_anything_v3_nearer_is_smaller: bool = True
    depth_anything_v3_process_res: int = 504
    depth_max_regions: int = 4
    text_exact_enabled: bool = False
    text_exact_model_path: str = "gpt_vision"
    text_exact_device: str = "cuda"
    text_exact_max_new_tokens: int = 128


class VisualExpertRegistry:
    def __init__(self) -> None:
        self._experts: dict[str, Any] = {}
        self._specs: dict[str, VisualExpertSpec] = {}
        self._aliases: dict[str, str] = {}

    def register(self, expert: Any) -> None:
        spec = expert.expert_spec()
        self._experts[spec.expert_name] = expert
        self._specs[spec.expert_name] = spec
        for alias in spec.aliases:
            alias_name = str(alias).strip().lower()
            if alias_name and alias_name != spec.expert_name:
                self._aliases[alias_name] = spec.expert_name

    def resolve_name(self, value: Any) -> str:
        name = str(value or "").strip().lower()
        if not name:
            return ""
        if name in self._experts:
            return name
        return self._aliases.get(name, "")

    def get(self, value: Any) -> Any | None:
        resolved = self.resolve_name(value)
        if not resolved:
            return None
        return self._experts.get(resolved)

    def get_required(self, value: Any) -> Any:
        expert = self.get(value)
        if expert is None:
            raise KeyError(f"Unknown visual expert: {value}")
        return expert

    def get_by_kind(self, controller_kind: str) -> Any | None:
        kind = str(controller_kind).strip().lower()
        for name, spec in self._specs.items():
            if spec.controller_kind == kind:
                return self._experts[name]
        return None

    def get_name_by_kind(self, controller_kind: str) -> str:
        kind = str(controller_kind).strip().lower()
        for name, spec in self._specs.items():
            if spec.controller_kind == kind:
                return name
        return ""

    def get_required_by_kind(self, controller_kind: str) -> Any:
        expert = self.get_by_kind(controller_kind)
        if expert is None:
            raise KeyError(f"No active visual expert registered for controller kind: {controller_kind}")
        return expert

    def planner_names(self) -> list[str]:
        return list(self._experts.keys())

    def planner_cards_text(self) -> str:
        blocks: list[str] = []
        for index, name in enumerate(self.planner_names(), start=1):
            spec = self._specs[name]
            alias_text = ""
            if spec.aliases:
                alias_text = f"\nAliases: {', '.join(f'`{item}`' for item in spec.aliases)}"
            blocks.append(f"{index}. {spec.planner_card}{alias_text}")
        return "\n\n".join(blocks)

    def describe_active(self) -> list[dict[str, Any]]:
        descriptions: list[dict[str, Any]] = []
        for name in self.planner_names():
            spec = self._specs[name]
            descriptions.append(
                {
                    "expert_name": spec.expert_name,
                    "class_name": spec.class_name,
                    "controller_kind": spec.controller_kind,
                    "real_backend": spec.real_backend,
                    "aliases": list(spec.aliases),
                }
            )
        return descriptions


def build_default_visual_expert_registry(
    *,
    fallback_expert: GPTFallbackVisionExpert,
    runtime_config: VisualExpertRuntimeConfig | None = None,
) -> VisualExpertRegistry:
    config = runtime_config or VisualExpertRuntimeConfig()
    registry = VisualExpertRegistry()

    if config.groundingdino_enabled:
        groundingdino_ready, groundingdino_reason = GroundingDINO.is_configured(
            model_id=config.groundingdino_model_id,
        )
        if not groundingdino_ready:
            raise RuntimeError(f"GroundingDINO is enabled but unavailable: {groundingdino_reason}")
        registry.register(
            GroundingDINO(
                fallback_expert,
                model_id=config.groundingdino_model_id,
                device=config.groundingdino_device,
                box_threshold=config.groundingdino_box_threshold,
                text_threshold=config.groundingdino_text_threshold,
            )
        )

    if config.sam3_enabled:
        sam3_ready, sam3_reason = SAM3.is_configured(
            sam3_repo_path=config.sam3_repo_path,
            checkpoint_path=config.sam3_checkpoint_path or None,
            load_from_hf=config.sam3_load_from_hf,
        )
        if not sam3_ready:
            raise RuntimeError(f"SAM3 is enabled but unavailable: {sam3_reason}")
        registry.register(
            SAM3(
                fallback_expert,
                sam3_repo_path=config.sam3_repo_path,
                checkpoint_path=config.sam3_checkpoint_path or None,
                device=config.sam3_device,
                confidence_threshold=config.sam3_confidence_threshold,
                max_masks_per_seed=config.sam3_max_masks_per_seed,
                load_from_hf=config.sam3_load_from_hf,
            )
        )

    registry.register(CropVLMExpert(fallback_expert))
    registry.register(GeometryExpert())
    if config.depth_anything_v3_enabled:
        depth_ready, depth_reason = DepthAnything3Expert.is_configured(
            repo_path=config.depth_anything_v3_repo_path,
            model_id=config.depth_anything_v3_model_id,
        )
        if not depth_ready:
            raise RuntimeError(f"Depth Anything 3 is enabled but unavailable: {depth_reason}")
        registry.register(
            DepthAnything3Expert(
                repo_path=config.depth_anything_v3_repo_path,
                model_id=config.depth_anything_v3_model_id,
                device=config.depth_anything_v3_device,
                nearer_is_smaller=config.depth_anything_v3_nearer_is_smaller,
                process_res=config.depth_anything_v3_process_res,
            )
        )
    if config.text_exact_enabled:
        text_ready, text_reason = TextExactExpert.is_configured(model_path=config.text_exact_model_path)
        if not text_ready:
            raise RuntimeError(f"TextExactExpert is enabled but unavailable: {text_reason}")
        registry.register(
            TextExactExpert(
                fallback_expert=fallback_expert,
                model_path=config.text_exact_model_path,
                device=config.text_exact_device,
                max_new_tokens=config.text_exact_max_new_tokens,
            )
        )
    return registry
