from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from autoeval.experts.base import ExpertOutcome, VisualExpertSpec, normalize_bbox
from autoeval.stage1.schemas import GeometryQuery


@dataclass
class SpatialShape:
    bbox: list[float]
    mask: np.ndarray | None
    image_size: tuple[int, int] | None
    region_ids: list[str]
    mask_used: bool


def _area(bbox: list[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _mask_area(mask: np.ndarray | None) -> float | None:
    if mask is None:
        return None
    return float(np.count_nonzero(mask))


def _normalize_relative_size_comparison(metadata: dict[str, Any]) -> str:
    raw = str(metadata.get("comparison", "")).strip().lower()
    claim = str(metadata.get("claim", "")).strip().lower()
    note = str(metadata.get("note", "")).strip().lower()
    text = " ".join(part for part in (raw, claim, note) if part).strip()
    if not text:
        return ""
    if any(token in text for token in ("larger", "bigger", "greater")):
        return "larger"
    if any(token in text for token in ("smaller", "less", "tinier")):
        return "smaller"
    if any(token in text for token in ("similar", "same size", "same-sized", "comparable")):
        return "similar"
    return raw


def _intersection(box_a: list[float], box_b: list[float]) -> list[float]:
    return [
        max(box_a[0], box_b[0]),
        max(box_a[1], box_b[1]),
        min(box_a[2], box_b[2]),
        min(box_a[3], box_b[3]),
    ]


def _intersection_area(box_a: list[float], box_b: list[float]) -> float:
    inter = _intersection(box_a, box_b)
    return max(0.0, inter[2] - inter[0]) * max(0.0, inter[3] - inter[1])


def _center(bbox: list[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _x_overlap(box_a: list[float], box_b: list[float]) -> float:
    return max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))


def _y_overlap(box_a: list[float], box_b: list[float]) -> float:
    return max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))


def _union_bbox(boxes: list[list[float]]) -> list[float]:
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def _binary_mask_from_path(mask_path: str | Path) -> tuple[np.ndarray | None, tuple[int, int] | None]:
    path = Path(mask_path)
    if not path.exists():
        return None, None
    mask = Image.open(path).convert("L")
    data = np.array(mask) > 0
    return data, mask.size


def _mask_bbox(mask: np.ndarray) -> list[float] | None:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)
    height, width = mask.shape
    return normalize_bbox(
        [
            float(x_min) / float(width),
            float(y_min) / float(height),
            float(x_max + 1) / float(width),
            float(y_max + 1) / float(height),
        ]
    )


def _resample_mask(mask: np.ndarray, *, max_side: int = 256) -> np.ndarray:
    height, width = mask.shape
    longest = max(height, width)
    if longest <= max_side:
        return mask
    scale = max_side / float(longest)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    image = Image.fromarray(mask.astype("uint8") * 255, mode="L")
    resized = image.resize(new_size, Image.NEAREST)
    return np.array(resized) > 0


def _sample_foreground(mask: np.ndarray, *, max_points: int = 512) -> np.ndarray:
    coords = np.argwhere(mask)
    if len(coords) <= max_points:
        return coords.astype(np.float32)
    step = max(1, len(coords) // max_points)
    return coords[::step][:max_points].astype(np.float32)


def _min_mask_distance(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    mask_a_small = _resample_mask(mask_a)
    mask_b_small = _resample_mask(mask_b)
    if np.any(mask_a_small & mask_b_small):
        return 0.0
    points_a = _sample_foreground(mask_a_small)
    points_b = _sample_foreground(mask_b_small)
    if len(points_a) == 0 or len(points_b) == 0:
        return float("inf")
    diffs = points_a[:, None, :] - points_b[None, :, :]
    squared = np.sum(diffs * diffs, axis=2)
    min_distance = float(np.sqrt(np.min(squared)))
    diagonal = max(1.0, float(np.hypot(*mask_a_small.shape)))
    # Adjacent foreground pixels represent contact even if their coordinate gap is 1 pixel.
    return max(0.0, min_distance - 1.0) / diagonal


def _bbox_edge_distance(box_a: list[float], box_b: list[float]) -> float:
    dx = max(box_b[0] - box_a[2], box_a[0] - box_b[2], 0.0)
    dy = max(box_b[1] - box_a[3], box_a[1] - box_b[3], 0.0)
    return float(np.hypot(dx, dy))


def _relative_gap_tolerance(query: GeometryQuery, *, default: float = 0.03) -> float:
    if query.tolerance is None:
        return default
    return max(0.0, min(0.3, float(query.tolerance)))


class GeometryExpert:
    expert_name = "geometry"
    controller_kind = "geometry"
    expert_aliases: tuple[str, ...] = ()

    @classmethod
    def planner_card(cls) -> str:
        return (
            "Expert: `geometry`\n"
            "Class: `GeometryExpert`\n"
            "Role: run programmatic 2D spatial checks over already localized regions or masks.\n"
            "Best for: left/right, above/below, overlap, containment, contact, relative size, and raw localized count sanity checks.\n"
            "Inputs: a structured `geometry_query` with explicit region ids and localized regions.\n"
            "Output: a verdict plus raw geometric measurements.\n"
            "Do not use for: inferring relation type from text, semantic judgments, OCR, or depth reasoning."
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

    def evaluate(
        self,
        *,
        geometry_query: GeometryQuery,
        candidate_regions: list[dict[str, Any]],
    ) -> ExpertOutcome:
        region_map = {
            str(region.get("region_id")): region
            for region in candidate_regions
            if str(region.get("region_id", "")).strip()
        }
        subject_regions = [region_map[region_id] for region_id in geometry_query.subject_region_ids if region_id in region_map]
        object_regions = [region_map[region_id] for region_id in geometry_query.object_region_ids if region_id in region_map]
        anchor_regions = [region_map[region_id] for region_id in geometry_query.anchor_region_ids if region_id in region_map]

        if geometry_query.op == "count":
            return self._evaluate_count(query=geometry_query, subject_regions=subject_regions)

        subject_shape = self._aggregate_shape(subject_regions)
        object_shape = self._aggregate_shape(object_regions) if object_regions else None
        anchor_shape = self._aggregate_shape(anchor_regions) if anchor_regions else None
        if subject_shape is None:
            return self._invalid_geometry("Geometry requires localized subject regions.")
        if geometry_query.op not in {"count"} and geometry_query.op != "floating" and object_shape is None:
            return self._invalid_geometry("Geometry requires localized object regions for this operation.")

        if geometry_query.op == "left_of":
            return self._evaluate_horizontal(subject_shape, object_shape, query=geometry_query, expect="left")
        if geometry_query.op == "right_of":
            return self._evaluate_horizontal(subject_shape, object_shape, query=geometry_query, expect="right")
        if geometry_query.op == "above":
            return self._evaluate_vertical(subject_shape, object_shape, query=geometry_query, expect="above")
        if geometry_query.op == "below":
            return self._evaluate_vertical(subject_shape, object_shape, query=geometry_query, expect="below")
        if geometry_query.op == "overlap":
            return self._evaluate_overlap(subject_shape, object_shape, query=geometry_query)
        if geometry_query.op == "inside":
            return self._evaluate_inside(subject_shape, object_shape, query=geometry_query)
        if geometry_query.op == "contains":
            return self._evaluate_inside(object_shape, subject_shape, query=geometry_query, reverse=True)
        if geometry_query.op == "contact":
            return self._evaluate_contact(subject_shape, object_shape, query=geometry_query)
        if geometry_query.op == "relative_size":
            return self._evaluate_relative_size(subject_shape, object_shape, query=geometry_query)
        return self._invalid_geometry(f"Unsupported geometry operation: {geometry_query.op}")

    def _invalid_geometry(self, summary: str) -> ExpertOutcome:
        return ExpertOutcome(
            status="ok",
            verdict="uncertain",
            confidence=0.2,
            summary=summary,
            backend={
                "backend_type": "programmatic",
                "expert_name": self.expert_name,
                "fallback_used": False,
                "real_backend": True,
            },
        )

    def _shape_from_region(self, region: dict[str, Any]) -> SpatialShape | None:
        bbox = normalize_bbox(region.get("bbox"))
        mask = None
        image_size = None
        mask_used = False
        mask_path = region.get("mask_path")
        if mask_path:
            mask, image_size = _binary_mask_from_path(mask_path)
            if mask is not None:
                mask_bbox = _mask_bbox(mask)
                if mask_bbox is not None:
                    bbox = mask_bbox
                    mask_used = True
        if bbox is None:
            return None
        return SpatialShape(
            bbox=bbox,
            mask=mask if mask_used else None,
            image_size=image_size,
            region_ids=[str(region.get("region_id"))] if str(region.get("region_id", "")).strip() else [],
            mask_used=mask_used,
        )

    def _aggregate_shape(self, regions: list[dict[str, Any]]) -> SpatialShape | None:
        shapes = [self._shape_from_region(region) for region in regions]
        shapes = [shape for shape in shapes if shape is not None]
        if not shapes:
            return None
        union_bbox = _union_bbox([shape.bbox for shape in shapes])
        masks = [shape.mask for shape in shapes if shape.mask is not None]
        mask = None
        image_size = None
        mask_used = False
        if masks:
            base_shape = masks[0].shape
            if all(item.shape == base_shape for item in masks):
                mask = np.zeros(base_shape, dtype=bool)
                for item in masks:
                    mask |= item
                image_size = shapes[0].image_size
                mask_used = True
        return SpatialShape(
            bbox=union_bbox,
            mask=mask,
            image_size=image_size,
            region_ids=[region_id for shape in shapes for region_id in shape.region_ids],
            mask_used=mask_used,
        )

    def _evaluate_horizontal(
        self,
        subject: SpatialShape,
        obj: SpatialShape | None,
        *,
        query: GeometryQuery,
        expect: str,
    ) -> ExpertOutcome:
        if obj is None:
            return self._invalid_geometry("Horizontal relation requires localized object regions.")
        margin = _relative_gap_tolerance(query)
        subject_center_x, _ = _center(subject.bbox)
        object_center_x, _ = _center(obj.bbox)
        overlap_ratio = _x_overlap(subject.bbox, obj.bbox) / max(
            1e-6,
            min(subject.bbox[2] - subject.bbox[0], obj.bbox[2] - obj.bbox[0]),
        )
        if expect == "left":
            forward_gap = obj.bbox[0] - subject.bbox[2]
            reverse_gap = subject.bbox[0] - obj.bbox[2]
            center_delta = object_center_x - subject_center_x
        else:
            forward_gap = subject.bbox[0] - obj.bbox[2]
            reverse_gap = obj.bbox[0] - subject.bbox[2]
            center_delta = subject_center_x - object_center_x
        measurements = {
            "forward_gap": round(forward_gap, 4),
            "reverse_gap": round(reverse_gap, 4),
            "x_overlap_ratio": round(overlap_ratio, 4),
            "center_delta": round(center_delta, 4),
        }
        if forward_gap >= margin:
            return self._build_outcome("supported", 0.86, f"Structured geometry supports `{query.op}`.", measurements, subject, obj)
        if reverse_gap >= margin:
            return self._build_outcome("contradicted", 0.84, f"Structured geometry contradicts `{query.op}`.", measurements, subject, obj)
        if overlap_ratio > 0.2:
            return self._build_outcome("uncertain", 0.44, "The two regions overlap too much for a confident horizontal ordering.", measurements, subject, obj)
        if center_delta > margin * 0.75:
            return self._build_outcome("supported", 0.62, f"Centers weakly support `{query.op}`, but extents are not well separated.", measurements, subject, obj)
        if center_delta < -margin * 0.75:
            return self._build_outcome("contradicted", 0.62, f"Centers weakly contradict `{query.op}`, but extents are not well separated.", measurements, subject, obj)
        return self._build_outcome("uncertain", 0.4, "Horizontal ordering is too close to call from the current extents.", measurements, subject, obj)

    def _evaluate_vertical(
        self,
        subject: SpatialShape,
        obj: SpatialShape | None,
        *,
        query: GeometryQuery,
        expect: str,
    ) -> ExpertOutcome:
        if obj is None:
            return self._invalid_geometry("Vertical relation requires localized object regions.")
        margin = _relative_gap_tolerance(query)
        _, subject_center_y = _center(subject.bbox)
        _, object_center_y = _center(obj.bbox)
        overlap_ratio = _y_overlap(subject.bbox, obj.bbox) / max(
            1e-6,
            min(subject.bbox[3] - subject.bbox[1], obj.bbox[3] - obj.bbox[1]),
        )
        if expect == "above":
            forward_gap = obj.bbox[1] - subject.bbox[3]
            reverse_gap = subject.bbox[1] - obj.bbox[3]
            center_delta = object_center_y - subject_center_y
        else:
            forward_gap = subject.bbox[1] - obj.bbox[3]
            reverse_gap = obj.bbox[1] - subject.bbox[3]
            center_delta = subject_center_y - object_center_y
        measurements = {
            "forward_gap": round(forward_gap, 4),
            "reverse_gap": round(reverse_gap, 4),
            "y_overlap_ratio": round(overlap_ratio, 4),
            "center_delta": round(center_delta, 4),
        }
        if forward_gap >= margin:
            return self._build_outcome("supported", 0.86, f"Structured geometry supports `{query.op}`.", measurements, subject, obj)
        if reverse_gap >= margin:
            return self._build_outcome("contradicted", 0.84, f"Structured geometry contradicts `{query.op}`.", measurements, subject, obj)
        if overlap_ratio > 0.2:
            return self._build_outcome("uncertain", 0.44, "The two regions overlap too much for a confident vertical ordering.", measurements, subject, obj)
        if center_delta > margin * 0.75:
            return self._build_outcome("supported", 0.62, f"Centers weakly support `{query.op}`, but extents are not well separated.", measurements, subject, obj)
        if center_delta < -margin * 0.75:
            return self._build_outcome("contradicted", 0.62, f"Centers weakly contradict `{query.op}`, but extents are not well separated.", measurements, subject, obj)
        return self._build_outcome("uncertain", 0.4, "Vertical ordering is too close to call from the current extents.", measurements, subject, obj)

    def _evaluate_overlap(self, subject: SpatialShape, obj: SpatialShape | None, *, query: GeometryQuery) -> ExpertOutcome:
        if obj is None:
            return self._invalid_geometry("Overlap requires localized object regions.")
        inter = _intersection_area(subject.bbox, obj.bbox)
        ratio = inter / max(1e-6, min(_area(subject.bbox), _area(obj.bbox)))
        measurements = {"intersection_over_min_area": round(ratio, 4)}
        if ratio >= 0.35:
            return self._build_outcome("supported", 0.84, "The two localized regions overlap substantially.", measurements, subject, obj)
        if ratio <= 0.02:
            return self._build_outcome("contradicted", 0.8, "The two localized regions barely overlap.", measurements, subject, obj)
        return self._build_outcome("uncertain", 0.46, "The overlap is weak and not decisive.", measurements, subject, obj)

    def _evaluate_inside(
        self,
        subject: SpatialShape,
        obj: SpatialShape | None,
        *,
        query: GeometryQuery,
        reverse: bool = False,
    ) -> ExpertOutcome:
        if obj is None:
            return self._invalid_geometry("Containment requires localized object regions.")
        inter = _intersection_area(subject.bbox, obj.bbox)
        containment = inter / max(1e-6, _area(subject.bbox))
        measurements = {"containment_ratio": round(containment, 4)}
        if containment >= 0.9:
            summary = "The localized subject lies mostly inside the localized object."
            if reverse:
                summary = "The localized subject mostly contains the localized object."
            return self._build_outcome("supported", 0.84, summary, measurements, subject, obj)
        if containment <= 0.25:
            summary = "The localized subject is mostly outside the localized object."
            if reverse:
                summary = "The localized subject does not contain the localized object."
            return self._build_outcome("contradicted", 0.8, summary, measurements, subject, obj)
        return self._build_outcome("uncertain", 0.46, "Containment is partial and not decisive.", measurements, subject, obj)

    def _evaluate_contact(self, subject: SpatialShape, obj: SpatialShape | None, *, query: GeometryQuery) -> ExpertOutcome:
        if obj is None:
            return self._invalid_geometry("Contact requires localized object regions.")
        tolerance = _relative_gap_tolerance(query, default=0.02)
        used_mask = bool(subject.mask is not None and obj.mask is not None)
        if used_mask:
            distance = _min_mask_distance(subject.mask, obj.mask)
        else:
            distance = _bbox_edge_distance(subject.bbox, obj.bbox)
        measurements = {
            "contact_distance": round(distance, 4),
            "mask_distance_used": used_mask,
        }
        if distance <= tolerance:
            return self._build_outcome("supported", 0.82, "The localized regions are touching or extremely close.", measurements, subject, obj)
        if distance >= tolerance * 2.0:
            return self._build_outcome("contradicted", 0.78, "The localized regions are clearly separated.", measurements, subject, obj)
        return self._build_outcome("uncertain", 0.45, "The localized regions are close, but contact is not decisive.", measurements, subject, obj)

    def _evaluate_relative_size(self, subject: SpatialShape, obj: SpatialShape | None, *, query: GeometryQuery) -> ExpertOutcome:
        if obj is None:
            return self._invalid_geometry("Relative size requires localized object regions.")
        comparison = _normalize_relative_size_comparison(query.metadata)
        subject_bbox_area = _area(subject.bbox)
        object_bbox_area = _area(obj.bbox)
        subject_mask_area = _mask_area(subject.mask)
        object_mask_area = _mask_area(obj.mask)
        use_mask_area = (
            subject_mask_area is not None
            and object_mask_area is not None
            and set(subject.region_ids) != set(obj.region_ids)
        )
        if use_mask_area:
            subject_area = subject_mask_area
            object_area = object_mask_area
            measurement_mode = "mask_area"
        else:
            subject_area = subject_bbox_area
            object_area = object_bbox_area
            measurement_mode = "bbox_area"
        ratio = subject_area / max(1e-6, object_area)
        measurements = {
            "size_ratio": round(ratio, 4),
            "comparison": comparison or "unspecified",
            "measurement_mode": measurement_mode,
            "subject_mask_area": round(subject_mask_area, 4) if subject_mask_area is not None else None,
            "object_mask_area": round(object_mask_area, 4) if object_mask_area is not None else None,
            "subject_bbox_area": round(subject_bbox_area, 4),
            "object_bbox_area": round(object_bbox_area, 4),
        }
        if comparison == "larger":
            if ratio >= 1.25:
                return self._build_outcome("supported", 0.66, "Area ratio weakly supports the subject being larger.", measurements, subject, obj)
            if ratio <= 0.8:
                return self._build_outcome("contradicted", 0.66, "Area ratio weakly contradicts the subject being larger.", measurements, subject, obj)
        elif comparison == "smaller":
            if ratio <= 0.8:
                return self._build_outcome("supported", 0.66, "Area ratio weakly supports the subject being smaller.", measurements, subject, obj)
            if ratio >= 1.25:
                return self._build_outcome("contradicted", 0.66, "Area ratio weakly contradicts the subject being smaller.", measurements, subject, obj)
        elif comparison == "similar":
            if 0.8 <= ratio <= 1.25:
                return self._build_outcome("supported", 0.62, "Area ratio weakly supports similar size.", measurements, subject, obj)
            if ratio <= 0.55 or ratio >= 1.8:
                return self._build_outcome("contradicted", 0.62, "Area ratio weakly contradicts similar size.", measurements, subject, obj)
        return self._build_outcome("uncertain", 0.4, "Relative size is weak evidence and not decisive here.", measurements, subject, obj)

    def _evaluate_count(self, *, query: GeometryQuery, subject_regions: list[dict[str, Any]]) -> ExpertOutcome:
        expected = query.expected_count
        observed = len(
            [
                str(region.get("region_id"))
                for region in subject_regions
                if str(region.get("region_id", "")).strip()
            ]
        )
        measurements = {
            "observed_count": observed,
            "expected_count": expected,
            "count_reliability": "raw_region_count",
        }
        if expected is None:
            return self._build_outcome("uncertain", 0.25, "Structured count requires `expected_count`.", measurements, None, None, used_regions=subject_regions)
        if observed == expected:
            return self._build_outcome("supported", 0.82, "Raw localized region count matches the expected count.", measurements, None, None, used_regions=subject_regions)
        if observed == 0:
            return self._build_outcome("uncertain", 0.28, "No localized instances were available for structured counting.", measurements, None, None, used_regions=subject_regions)
        return self._build_outcome(
            "uncertain",
            0.46,
            "Raw localized region count differs from the expected count, but this may reflect localization granularity rather than true instance count.",
            measurements,
            None,
            None,
            used_regions=subject_regions,
        )

    def _build_outcome(
        self,
        verdict: str,
        confidence: float,
        summary: str,
        measurements: dict[str, Any],
        subject: SpatialShape | None,
        obj: SpatialShape | None,
        *,
        used_regions: list[dict[str, Any]] | None = None,
    ) -> ExpertOutcome:
        used = used_regions if used_regions is not None else []
        if not used:
            if subject is not None:
                used.extend({"region_id": region_id} for region_id in subject.region_ids)
            if obj is not None:
                used.extend({"region_id": region_id} for region_id in obj.region_ids)
        mask_used = bool((subject and subject.mask_used) or (obj and obj.mask_used))
        return ExpertOutcome(
            status="ok",
            verdict=verdict,
            confidence=confidence,
            summary=summary,
            raw_output={
                "op": measurements.get("op"),
                "measurements": measurements,
                "used_regions": used,
                "mask_used": mask_used,
                "bbox_fallback_used": not mask_used,
            },
            backend={
                "backend_type": "programmatic",
                "expert_name": self.expert_name,
                "fallback_used": False,
                "real_backend": True,
            },
        )
