from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExpertOutcome:
    status: str
    verdict: str
    confidence: float
    summary: str
    candidate_regions: list[dict[str, Any]] = field(default_factory=list)
    raw_output: dict[str, Any] = field(default_factory=dict)
    backend: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VisualExpertSpec:
    expert_name: str
    class_name: str
    controller_kind: str
    planner_card: str
    real_backend: bool
    aliases: tuple[str, ...] = ()


def normalize_bbox(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(x1 + 1e-6, min(1.0, x2))
    y2 = max(y1 + 1e-6, min(1.0, y2))
    return [x1, y1, x2, y2]


def dedupe_regions(regions: list[dict[str, Any]], limit: int = 3) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    deduped: list[dict[str, Any]] = []
    for region in regions:
        bbox = normalize_bbox(region.get("bbox"))
        normalized = dict(region)
        if bbox is not None:
            key = ("bbox", *[round(item, 4) for item in bbox])
            normalized["bbox"] = bbox
        elif region.get("mask_path"):
            key = ("mask_path", str(region.get("mask_path")).strip())
        else:
            continue
        if key in seen:
            continue
        seen.add(key)
        deduped.append(normalized)
        if len(deduped) >= limit:
            break
    return deduped
