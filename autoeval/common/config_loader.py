from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from autoeval.experts.registry import VisualExpertRuntimeConfig
from autoeval.main.run_benchmark import BenchmarkRuntimeConfig
from autoeval.stage2.target_controller import ControllerBudgets


DEFAULT_EXPERT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "config_expert_required.yaml"


def load_visual_expert_runtime_config(
    config_path: str | None = None,
) -> tuple[VisualExpertRuntimeConfig, ControllerBudgets, BenchmarkRuntimeConfig, str]:
    resolved_path = Path(config_path).expanduser().resolve() if config_path else DEFAULT_EXPERT_CONFIG_PATH.resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Expert config not found: {resolved_path}. Copy configs/config_expert_full_template.yaml "
            "to configs/config_expert_local.yaml, set local visual-expert paths, and pass it with --expert-config."
        )

    payload = yaml.safe_load(resolved_path.read_text()) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expert config must be a mapping, got: {type(payload).__name__}")

    grounding = _section(payload, "groundingdino")
    sam3 = _section(payload, "sam3")
    depth = _section(payload, "depth_anything_v3")
    text_exact = _section(payload, "text_exact")
    runtime = _section(payload, "runtime")
    stage2_tool_limits = _section(payload, "stage2_tool_limits")
    stage2_controller_budgets = _section(payload, "stage2_controller_budgets")
    benchmark_runtime = _section(payload, "benchmark_runtime")
    groundingdino_enabled = _as_bool(grounding.get("enabled"), default=True)
    sam3_enabled = _as_bool(sam3.get("enabled"), default=True)
    depth_anything_v3_enabled = _as_bool(depth.get("enabled"), default=True)
    text_exact_enabled = _as_bool(text_exact.get("enabled"), default=True)
    text_exact_model_path = _as_str(text_exact.get("model_path"), default="zai-org/GLM-OCR")
    require_visual_experts = _as_bool(runtime.get("require_visual_experts"), default=True)
    if require_visual_experts:
        _validate_required_visual_experts(
            groundingdino_enabled=groundingdino_enabled,
            sam3_enabled=sam3_enabled,
            depth_anything_v3_enabled=depth_anything_v3_enabled,
            text_exact_enabled=text_exact_enabled,
            text_exact_model_path=text_exact_model_path,
        )
    return (
        VisualExpertRuntimeConfig(
            groundingdino_enabled=groundingdino_enabled,
            groundingdino_model_id=_as_str(grounding.get("model_id"), default="IDEA-Research/grounding-dino-base"),
            groundingdino_device=_as_str(grounding.get("device"), default="cuda"),
            groundingdino_box_threshold=_as_float(grounding.get("box_threshold"), default=0.35),
            groundingdino_text_threshold=_as_float(grounding.get("text_threshold"), default=0.25),
            sam3_enabled=sam3_enabled,
            sam3_repo_path=_as_str(sam3.get("repo_path"), default=""),
            sam3_checkpoint_path=_as_str(sam3.get("checkpoint_path"), default=""),
            sam3_device=_as_str(sam3.get("device"), default="cuda"),
            sam3_confidence_threshold=_as_float(sam3.get("confidence_threshold"), default=0.5),
            sam3_max_masks_per_seed=_as_int(sam3.get("max_masks_per_seed"), default=1),
            sam3_load_from_hf=_as_bool(sam3.get("load_from_hf"), default=False),
            depth_anything_v3_enabled=depth_anything_v3_enabled,
            depth_anything_v3_repo_path=_as_str(depth.get("repo_path"), default=""),
            depth_anything_v3_model_id=_as_str(depth.get("model_id"), default="depth-anything/DA3-GIANT-1.1"),
            depth_anything_v3_device=_as_str(depth.get("device"), default="cuda"),
            depth_anything_v3_nearer_is_smaller=_as_bool(depth.get("nearer_is_smaller"), default=True),
            depth_anything_v3_process_res=_as_positive_int(depth.get("process_res"), default=504),
            text_exact_enabled=text_exact_enabled,
            text_exact_model_path=text_exact_model_path,
            text_exact_device=_as_str(text_exact.get("device"), default="cuda"),
            text_exact_max_new_tokens=_as_positive_int(text_exact.get("max_new_tokens"), default=128),
            grounder_max_regions=_as_positive_int(stage2_tool_limits.get("grounder_max_regions"), default=2),
            segmenter_max_regions=_as_positive_int(stage2_tool_limits.get("segmenter_max_regions"), default=2),
            crop_vlm_max_crops=_as_positive_int(stage2_tool_limits.get("crop_vlm_max_crops"), default=2),
            geometry_max_regions=_as_positive_int(stage2_tool_limits.get("geometry_max_regions"), default=4),
            depth_max_regions=_as_positive_int(stage2_tool_limits.get("depth_max_regions"), default=4),
        ),
        ControllerBudgets(
            max_planner_turns=_as_positive_int(stage2_controller_budgets.get("max_planner_turns"), default=15),
            max_steps=_as_positive_int(stage2_controller_budgets.get("max_steps"), default=6),
            max_grounder_calls=_as_nonnegative_int(stage2_controller_budgets.get("max_grounder_calls"), default=3),
            max_segment_calls=_as_nonnegative_int(stage2_controller_budgets.get("max_segment_calls"), default=2),
            max_crop_calls=_as_nonnegative_int(stage2_controller_budgets.get("max_crop_calls"), default=2),
            max_geometry_calls=_as_nonnegative_int(stage2_controller_budgets.get("max_geometry_calls"), default=1),
            max_depth_calls=_as_nonnegative_int(stage2_controller_budgets.get("max_depth_calls"), default=1),
            max_text_calls=_as_nonnegative_int(stage2_controller_budgets.get("max_text_calls"), default=1),
            max_target_seconds=_as_positive_int(stage2_controller_budgets.get("max_target_seconds"), default=300),
        ),
        BenchmarkRuntimeConfig(
            max_row_seconds=_as_positive_int(benchmark_runtime.get("max_row_seconds"), default=1800),
            kill_grace_seconds=_as_positive_int(benchmark_runtime.get("kill_grace_seconds"), default=5),
            gpu_ids=_as_int_tuple(benchmark_runtime.get("gpu_ids"), default=()),
            workers_per_gpu=_as_positive_int(benchmark_runtime.get("workers_per_gpu"), default=1),
        ),
        str(resolved_path),
    )


def _validate_required_visual_experts(
    *,
    groundingdino_enabled: bool,
    sam3_enabled: bool,
    depth_anything_v3_enabled: bool,
    text_exact_enabled: bool,
    text_exact_model_path: str,
) -> None:
    disabled: list[str] = []
    if not groundingdino_enabled:
        disabled.append("groundingdino")
    if not sam3_enabled:
        disabled.append("sam3")
    if not depth_anything_v3_enabled:
        disabled.append("depth_anything_v3")
    if not text_exact_enabled:
        disabled.append("text_exact")
    if disabled:
        raise ValueError(
            "This artifact requires local visual experts by default. "
            f"Enable these config sections or set runtime.require_visual_experts=false explicitly: {disabled}"
        )
    if str(text_exact_model_path).strip().lower() == "gpt_vision":
        raise ValueError(
            "text_exact.model_path must point to a local OCR backend when runtime.require_visual_experts=true. "
            "Use zai-org/GLM-OCR, a local GLM-OCR path, or set runtime.require_visual_experts=false for GPT fallback mode."
        )


def _section(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Expert config section `{key}` must be a mapping.")
    return value


def _as_str(value: Any, *, default: str) -> str:
    if value is None:
        return default
    text = str(value)
    if not text.strip():
        return default
    return text


def _as_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Could not parse boolean value: {value}")


def _as_float(value: Any, *, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not parse float value: {value}") from exc


def _as_int(value: Any, *, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Could not parse integer value: {value}") from exc


def _as_positive_int(value: Any, *, default: int) -> int:
    parsed = _as_int(value, default=default)
    if parsed < 1:
        raise ValueError(f"Expected a positive integer value, got: {parsed}")
    return parsed


def _as_nonnegative_int(value: Any, *, default: int) -> int:
    parsed = _as_int(value, default=default)
    if parsed < 0:
        raise ValueError(f"Expected a non-negative integer value, got: {parsed}")
    return parsed


def _as_int_tuple(value: Any, *, default: tuple[int, ...]) -> tuple[int, ...]:
    if value is None:
        return tuple(default)
    items: list[Any]
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        text = str(value).strip()
        if not text:
            return tuple(default)
        items = [part.strip() for part in text.split(",") if str(part).strip()]
    parsed: list[int] = []
    for item in items:
        try:
            number = int(item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Could not parse integer list item: {item}") from exc
        if number < 0:
            raise ValueError(f"Expected non-negative GPU id, got: {number}")
        parsed.append(number)
    return tuple(parsed)
