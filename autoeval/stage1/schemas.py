from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def clamp_score(value: Any, default: float = 0.5) -> float:
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    text = str(value).strip().lower()
    label_map = {"pass": 0.86, "partial": 0.58, "fail": 0.16, "uncertain": 0.5}
    if text in label_map:
        return label_map[text]
    try:
        return max(0.0, min(1.0, float(text)))
    except ValueError:
        return default


def normalize_alignment_label(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"pass", "partial", "fail", "uncertain"}:
        return text
    return "uncertain"


def normalize_stage1_status(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"supported", "suspicious", "uncertain"}:
        return text
    if text in {"contradicted", "partial"}:
        return "suspicious"
    return "uncertain"


def normalize_priority(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"critical", "high", "medium", "low"}:
        return text
    return "medium"


def normalize_focality(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"focal", "supporting"}:
        return text
    return "supporting"


def normalize_evidence_role(value: Any, *, focality: str = "", target_type: str = "") -> str:
    text = str(value or "").strip().lower()
    if text in {"core", "disambiguation", "supporting"}:
        return text
    normalized_focality = normalize_focality(focality)
    normalized_target_type = str(target_type or "").strip().lower()
    if normalized_target_type in {"counterfactual_focal", "key_relation"}:
        return "core"
    if normalized_focality == "focal":
        return "core"
    return "supporting"


def normalize_verification_scope(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"local", "anchored", "global", "text"}:
        return text
    return "local"


def normalize_verification_mode(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"semantic", "geometry", "depth", "text"}:
        return text
    return "semantic"


def normalize_final_status(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"supported", "partially_supported", "uncertain", "contradicted"}:
        return text
    if text == "partial":
        return "partially_supported"
    return "uncertain"


def normalize_action_type(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"call_expert", "finalize"}:
        return text
    return "finalize"


def normalize_action_intent(value: Any, *, action_type: str = "") -> str:
    text = str(value or "").strip().lower()
    allowed = {
        "initial_localization",
        "refine_last_query",
        "refine_regions",
        "local_semantic_check",
        "geometry_check",
        "depth_check",
        "text_check",
        "finalize_from_evidence",
        "budget_forced_finalize",
    }
    if text in allowed:
        return text
    if action_type == "finalize":
        return "finalize_from_evidence"
    return "initial_localization"


def normalize_expert_name(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"grounder", "segmenter", "crop_vlm", "geometry", "depth", "text_exact", "text"}:
        return text
    return ""


def normalize_geometry_op(value: Any) -> str:
    text = str(value or "").strip().lower()
    allowed = {
        "left_of",
        "right_of",
        "above",
        "below",
        "overlap",
        "inside",
        "contains",
        "contact",
        "relative_size",
        "count",
    }
    return text if text in allowed else ""


def normalize_depth_op(value: Any) -> str:
    text = str(value or "").strip().lower()
    allowed = {
        "in_front_of",
        "behind",
        "closer_than",
        "farther_than",
        "same_depth",
        "floating",
    }
    return text if text in allowed else ""


def normalize_crop_primitive(value: Any) -> str:
    text = str(value or "").strip().lower()
    allowed = {
        "category",
        "abnormality",
        "attribute",
        "visibility",
        "relation",
    }
    return text if text in allowed else ""


def normalize_sam_mode(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"box", "point", "box_plus_point"}:
        return text
    return "box"


def normalize_point_space(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text == "crop_norm":
        return text
    return "crop_norm"


def priority_rank(priority: str) -> int:
    return {"critical": 0, "high": 1, "medium": 2, "low": 3}.get(priority, 2)


def status_score(status: str) -> float:
    return {
        "supported": 1.0,
        "partially_supported": 0.72,
        "uncertain": 0.5,
        "contradicted": 0.0,
    }.get(status, 0.5)


def stage1_status_score(status: str) -> float:
    return {"supported": 0.82, "suspicious": 0.3, "uncertain": 0.5}.get(status, 0.5)


@dataclass
class CropSemanticQuery:
    primitive_type: str = ""
    question: str = ""
    choices: list[str] = field(default_factory=list)
    supporting_only: bool = True
    is_compound: bool = False
    requires_exact_count: bool = False
    requires_exact_geometry: bool = False
    requires_exact_text: bool = False
    requires_global_relation: bool = False


@dataclass
class SegmentPointPlan:
    positive_points: list[list[float]] = field(default_factory=list)
    negative_points: list[list[float]] = field(default_factory=list)
    point_space: str = "crop_norm"
    why_point_mode: str = ""


@dataclass
class TextQuery:
    region_ids: list[str] = field(default_factory=list)
    expected_text: str = ""
    allow_near_miss_reread: bool = True


@dataclass
class GeometryQuery:
    op: str = ""
    subject_slot: str = "subject"
    subject_hint: str = ""
    object_slot: str = "object"
    object_hint: str = ""
    anchor_slots: list[str] = field(default_factory=list)
    anchor_hints: list[str] = field(default_factory=list)
    subject_region_ids: list[str] = field(default_factory=list)
    object_region_ids: list[str] = field(default_factory=list)
    anchor_region_ids: list[str] = field(default_factory=list)
    expected_count: int | None = None
    tolerance: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DepthQuery:
    op: str = ""
    subject_slot: str = "subject"
    subject_hint: str = ""
    object_slot: str = "object"
    object_hint: str = ""
    anchor_slots: list[str] = field(default_factory=list)
    anchor_hints: list[str] = field(default_factory=list)
    subject_region_ids: list[str] = field(default_factory=list)
    object_region_ids: list[str] = field(default_factory=list)
    anchor_region_ids: list[str] = field(default_factory=list)
    tolerance: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CoverageUnit:
    unit_id: str
    category: str
    summary: str
    graph_refs: list[str]
    required: bool = True
    rationale: str = ""


@dataclass
class HolisticReview:
    overall_alignment_label: str
    overall_alignment_score: float
    overall_rationale: str
    major_matches: list[str] = field(default_factory=list)
    major_mismatches: list[str] = field(default_factory=list)
    suspicious_areas: list[str] = field(default_factory=list)
    uncertain_areas: list[str] = field(default_factory=list)
    backend: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationTarget:
    target_id: str
    summary: str
    target_type: str
    polarity: str
    priority: str
    focality: str
    evidence_role: str
    verification_scope: str
    context_anchor: str
    graph_refs: list[str]
    anchor_refs: list[str]
    strict_needed: bool
    exactness_level: str
    stage1_status: str
    verification_mode: str = "semantic"
    expected_count: int | None = None
    expected_text: str = ""
    rationale: str = ""
    contrastive_alternatives: list[str] = field(default_factory=list)
    coverage_unit_ids: list[str] = field(default_factory=list)
    mandatory_reasons: list[str] = field(default_factory=list)
    selected_for_stage2: bool = True
    backend: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolTrace:
    action: str
    expert_name: str
    backend: dict[str, Any]
    status: str
    request: dict[str, Any] = field(default_factory=dict)
    response: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlannerDecision:
    action_type: str
    action_intent: str = ""
    expert_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    justification: str = ""
    final_status: str = "uncertain"
    confidence: float = 0.5
    rationale: str = ""
    evidence_summary: list[str] = field(default_factory=list)
    backend: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] = field(default_factory=dict)


@dataclass
class TargetVerificationResult:
    target_id: str
    final_status: str
    confidence: float
    rationale: str
    correction_score: float
    timed_out: bool = False
    termination_reason: str = ""
    elapsed_seconds: float = 0.0
    evidence_summary: list[str] = field(default_factory=list)
    tool_traces: list[ToolTrace] = field(default_factory=list)
    budgets_used: dict[str, int] = field(default_factory=dict)
    coverage: float = 0.0
    evidence_quality: str = "full_image_only"
    evidence_sources: list[str] = field(default_factory=list)
    count_summary: dict[str, Any] = field(default_factory=dict)
    backend: dict[str, Any] = field(default_factory=dict)
    raw_response: dict[str, Any] = field(default_factory=dict)


def coerce_geometry_query(value: Any) -> GeometryQuery | None:
    if not isinstance(value, dict):
        return None
    subject_slot = str(value.get("subject_slot", "subject")).strip().lower() or "subject"
    object_slot = str(value.get("object_slot", "object")).strip().lower() or "object"
    anchor_slots = [str(item).strip().lower() for item in value.get("anchor_slots", []) if str(item).strip()]
    anchor_hints = [str(item).strip()[:64] for item in value.get("anchor_hints", []) if str(item).strip()][:4]
    subject_region_ids = [str(item).strip() for item in value.get("subject_region_ids", []) if str(item).strip()]
    object_region_ids = [str(item).strip() for item in value.get("object_region_ids", []) if str(item).strip()]
    anchor_region_ids = [str(item).strip() for item in value.get("anchor_region_ids", []) if str(item).strip()]
    expected_count = value.get("expected_count")
    try:
        expected_count = int(expected_count) if expected_count is not None else None
    except (TypeError, ValueError):
        expected_count = None
    tolerance = value.get("tolerance")
    try:
        tolerance = float(tolerance) if tolerance is not None else None
    except (TypeError, ValueError):
        tolerance = None
    metadata = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
    query = GeometryQuery(
        op=normalize_geometry_op(value.get("op")),
        subject_slot=subject_slot,
        subject_hint=str(value.get("subject_hint", "")).strip()[:64],
        object_slot=object_slot,
        object_hint=str(value.get("object_hint", "")).strip()[:64],
        anchor_slots=anchor_slots,
        anchor_hints=anchor_hints,
        subject_region_ids=subject_region_ids,
        object_region_ids=object_region_ids,
        anchor_region_ids=anchor_region_ids,
        expected_count=expected_count,
        tolerance=tolerance,
        metadata={str(key): item for key, item in metadata.items()},
    )
    return query if query.op else None


def coerce_crop_query(value: Any) -> CropSemanticQuery | None:
    if not isinstance(value, dict):
        return None
    choices = [str(item).strip()[:80] for item in value.get("choices", []) if str(item).strip()][:4]
    query = CropSemanticQuery(
        primitive_type=normalize_crop_primitive(value.get("primitive_type")),
        question=str(value.get("question", "")).strip()[:220],
        choices=choices,
        supporting_only=bool(value.get("supporting_only", True)),
        is_compound=bool(value.get("is_compound", False)),
        requires_exact_count=bool(value.get("requires_exact_count", False)),
        requires_exact_geometry=bool(value.get("requires_exact_geometry", False)),
        requires_exact_text=bool(value.get("requires_exact_text", False)),
        requires_global_relation=bool(value.get("requires_global_relation", False)),
    )
    return query if query.primitive_type and query.question else None


def _coerce_norm_points(value: Any, *, limit: int) -> list[list[float]]:
    if not isinstance(value, list):
        return []
    points: list[list[float]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        try:
            x = max(0.0, min(1.0, float(item[0])))
            y = max(0.0, min(1.0, float(item[1])))
        except (TypeError, ValueError):
            continue
        points.append([x, y])
        if len(points) >= limit:
            break
    return points


def coerce_segment_point_plan(value: Any) -> SegmentPointPlan | None:
    if not isinstance(value, dict):
        return None
    return SegmentPointPlan(
        positive_points=_coerce_norm_points(value.get("positive_points"), limit=1),
        negative_points=_coerce_norm_points(value.get("negative_points"), limit=1),
        point_space=normalize_point_space(value.get("point_space")),
        why_point_mode=str(value.get("why_point_mode", "")).strip()[:160],
    )


def coerce_text_query(value: Any) -> TextQuery | None:
    if not isinstance(value, dict):
        return None
    region_ids = [str(item).strip() for item in value.get("region_ids", []) if str(item).strip()]
    expected_text = str(value.get("expected_text", "")).strip()
    return TextQuery(
        region_ids=region_ids,
        expected_text=expected_text,
        allow_near_miss_reread=bool(value.get("allow_near_miss_reread", True)),
    )


def coerce_depth_query(value: Any) -> DepthQuery | None:
    if not isinstance(value, dict):
        return None
    subject_slot = str(value.get("subject_slot", "subject")).strip().lower() or "subject"
    object_slot = str(value.get("object_slot", "object")).strip().lower() or "object"
    anchor_slots = [str(item).strip().lower() for item in value.get("anchor_slots", []) if str(item).strip()]
    anchor_hints = [str(item).strip()[:64] for item in value.get("anchor_hints", []) if str(item).strip()][:4]
    subject_region_ids = [str(item).strip() for item in value.get("subject_region_ids", []) if str(item).strip()]
    object_region_ids = [str(item).strip() for item in value.get("object_region_ids", []) if str(item).strip()]
    anchor_region_ids = [str(item).strip() for item in value.get("anchor_region_ids", []) if str(item).strip()]
    tolerance = value.get("tolerance")
    try:
        tolerance = float(tolerance) if tolerance is not None else None
    except (TypeError, ValueError):
        tolerance = None
    metadata = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
    query = DepthQuery(
        op=normalize_depth_op(value.get("op")),
        subject_slot=subject_slot,
        subject_hint=str(value.get("subject_hint", "")).strip()[:64],
        object_slot=object_slot,
        object_hint=str(value.get("object_hint", "")).strip()[:64],
        anchor_slots=anchor_slots,
        anchor_hints=anchor_hints,
        subject_region_ids=subject_region_ids,
        object_region_ids=object_region_ids,
        anchor_region_ids=anchor_region_ids,
        tolerance=tolerance,
        metadata={str(key): item for key, item in metadata.items()},
    )
    return query if query.op else None
