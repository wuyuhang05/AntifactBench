from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Protocol

from autoeval.common.json_utils import to_jsonable
from autoeval.data.benchmark_loader import BenchmarkRow
from autoeval.data.scene_graph_loader import (
    SceneGraph,
    scene_graph_counterfactual_focus_block,
    scene_graph_prompt_block,
)
from prompts.vqa.counterfactual_vqa_generation import COUNTERFACTUAL_VQA_GENERATION_SYSTEM_PROMPT
from prompts.vqa.counterfactual_vqa_validation import COUNTERFACTUAL_VQA_VALIDATION_SYSTEM_PROMPT


ANSWER_TYPES = (
    "count",
    "material",
    "color",
    "attribute",
    "relation",
    "part_replacement",
    "text",
    "binary",
    "multiple_choice",
)

PRIORITY_FLAGS = (
    "counterfactual_focal",
    "exact_count",
    "exact_text",
    "key_relation",
    "supporting_attribute",
)

PRIORITY_RANK = {
    "counterfactual_focal": 0,
    "exact_count": 1,
    "exact_text": 1,
    "key_relation": 2,
    "supporting_attribute": 3,
}

ANSWER_TYPE_RANK = {
    "count": 0,
    "text": 0,
    "material": 1,
    "part_replacement": 1,
    "relation": 2,
    "color": 3,
    "attribute": 4,
    "multiple_choice": 5,
    "binary": 6,
}

BROAD_QUESTION_PATTERNS = (
    "what is unusual",
    "what's unusual",
    "what is strange",
    "what's strange",
    "what is wrong",
    "what's wrong",
    "what seems wrong",
    "what is odd",
    "describe the image",
    "what does the image show",
)

IMAGE_DEPENDENT_PATTERNS = (
    "visible",
    "clearly seen",
    "clearly visible",
    "occluded",
    "hidden",
    "blocked",
    "realistic",
    "natural",
    "aesthetic",
    "artifact",
    "blur",
    "quality",
)


class VQALLMClient(Protocol):
    def available(self) -> bool: ...

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_text: str,
        image_paths: list[str] | None = None,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any] | list[Any] | None: ...


@dataclass
class ValidationResult:
    is_valid: bool
    priority: str
    quality_flags: list[str]
    reason: str


class CounterfactualVQAGenerator:
    """Generate text-grounded counterfactual VQA items from caption + scene graph."""

    def __init__(
        self,
        client: VQALLMClient,
        *,
        max_questions_per_row: int = 3,
        validate_items: bool = True,
        max_output_tokens: int = 8000,
    ) -> None:
        self.client = client
        self.max_questions_per_row = max(0, min(int(max_questions_per_row), 3))
        self.validate_items = bool(validate_items)
        self.max_output_tokens = int(max_output_tokens)

    def generate_for_row(self, *, row: BenchmarkRow, scene_graph: SceneGraph) -> list[dict[str, Any]]:
        self._ensure_client_available()
        if self.max_questions_per_row <= 0:
            return []

        payload = self.client.generate_json(
            system_prompt=COUNTERFACTUAL_VQA_GENERATION_SYSTEM_PROMPT,
            user_text=self._build_generation_user_text(row=row, scene_graph=scene_graph),
            image_paths=[],
            max_output_tokens=self.max_output_tokens,
        )
        candidates = self._coerce_generation_payload(payload, row=row, scene_graph=scene_graph)
        kept: list[dict[str, Any]] = []
        for item in candidates:
            if self.validate_items:
                validation = self._validate_item(item=item, row=row, scene_graph=scene_graph)
                if not validation.is_valid:
                    continue
                item = self._merge_validation(item=item, validation=validation)
            else:
                local_reasons = self._local_invalid_reasons(item)
                if local_reasons:
                    continue
            kept.append(item)
        return self._select_items(kept)

    def _ensure_client_available(self) -> None:
        available = getattr(self.client, "available", None)
        if callable(available) and not bool(available()):
            raise RuntimeError("Counterfactual VQA generation requires an available text LLM client.")

    def _build_generation_user_text(self, *, row: BenchmarkRow, scene_graph: SceneGraph) -> str:
        binding_metadata = {
            "source_row_id": row.row_id,
            "testcase_id": row.testcase_id,
            "image_path": row.image_path,
            "img_path": row.img_path,
            "model": row.model,
            "score": row.score,
        }
        reasoning_trace = scene_graph.raw.get("reasoning_trace") or {}
        return (
            f"Question budget: {self.max_questions_per_row}\n\n"
            "Binding metadata for output only. Do not use image_path/img_path/model/score to derive answers:\n"
            f"{json.dumps(binding_metadata, ensure_ascii=True, sort_keys=True)}\n\n"
            "Caption:\n"
            f"{row.caption or scene_graph.caption}\n\n"
            "Scene graph:\n"
            f"{scene_graph_prompt_block(scene_graph)}\n\n"
            f"{scene_graph_counterfactual_focus_block(scene_graph)}\n\n"
            "Reasoning trace JSON:\n"
            f"{json.dumps(reasoning_trace, ensure_ascii=True, sort_keys=True)}\n"
        )

    def _build_validation_user_text(self, *, item: dict[str, Any], row: BenchmarkRow, scene_graph: SceneGraph) -> str:
        return (
            "Validate this generated VQA item. Use only the caption and scene graph text.\n\n"
            "Caption:\n"
            f"{row.caption or scene_graph.caption}\n\n"
            "Scene graph:\n"
            f"{scene_graph_prompt_block(scene_graph)}\n\n"
            f"{scene_graph_counterfactual_focus_block(scene_graph)}\n\n"
            "VQA item:\n"
            f"{json.dumps(to_jsonable(item), ensure_ascii=True, sort_keys=True)}\n"
        )

    def _coerce_generation_payload(
        self,
        payload: dict[str, Any] | list[Any] | None,
        *,
        row: BenchmarkRow,
        scene_graph: SceneGraph,
    ) -> list[dict[str, Any]]:
        raw_items: Any = []
        if isinstance(payload, dict):
            for key in ("items", "questions", "vqa_items"):
                if isinstance(payload.get(key), list):
                    raw_items = payload[key]
                    break
            if not raw_items and self._looks_like_item(payload):
                raw_items = [payload]
        elif isinstance(payload, list):
            raw_items = payload

        items: list[dict[str, Any]] = []
        for index, raw_item in enumerate(raw_items if isinstance(raw_items, list) else [], start=1):
            item = self._coerce_item(raw_item, row=row, scene_graph=scene_graph, index=index)
            if item is not None:
                items.append(item)
        return items

    def _looks_like_item(self, payload: dict[str, Any]) -> bool:
        return any(key in payload for key in ("question", "answer", "answer_type"))

    def _coerce_item(
        self,
        raw_item: Any,
        *,
        row: BenchmarkRow,
        scene_graph: SceneGraph,
        index: int,
    ) -> dict[str, Any] | None:
        if not isinstance(raw_item, dict):
            return None
        question = _clean_question(raw_item.get("question"))
        if not question:
            return None

        answer = raw_item.get("answer")
        if _is_blank_answer(answer):
            return None

        choices = _normalize_choices(raw_item.get("choices"))
        answer_type = _normalize_answer_type(raw_item.get("answer_type"), question=question, choices=choices, answer=answer)
        acceptable_answers = _normalize_acceptable_answers(raw_item.get("acceptable_answers"), answer=answer)
        if answer_type == "multiple_choice" and not _answer_in_choices(answer, choices):
            choices = [_answer_to_text(answer), *choices]

        graph_refs, graph_ref_flags = _normalize_graph_refs(raw_item.get("graph_refs"), scene_graph)
        quality_flags = _normalize_quality_flags(raw_item.get("quality_flags"))
        priority = _normalize_priority(raw_item.get("priority"))
        if priority:
            quality_flags = _merge_unique(quality_flags, [priority])
        if answer_type == "count":
            quality_flags = _merge_unique(quality_flags, ["exact_count"])
        if answer_type == "text":
            quality_flags = _merge_unique(quality_flags, ["exact_text"])
        quality_flags = _merge_unique(quality_flags, graph_ref_flags)

        counterfactual_point = _clean_text(
            raw_item.get("counterfactual_point")
            or raw_item.get("obligation")
            or raw_item.get("summary")
            or _fallback_counterfactual_point(scene_graph)
        )
        rationale = _clean_text(raw_item.get("rationale") or raw_item.get("reason") or "")

        return {
            "source_row_id": row.row_id,
            "testcase_id": row.testcase_id,
            "image_path": row.image_path,
            "question_id": _question_id(row=row, index=index),
            "question": question,
            "answer_type": answer_type,
            "choices": choices,
            "answer": answer,
            "acceptable_answers": acceptable_answers,
            "counterfactual_point": counterfactual_point,
            "graph_refs": graph_refs,
            "rationale": rationale,
            "quality_flags": quality_flags,
        }

    def _validate_item(self, *, item: dict[str, Any], row: BenchmarkRow, scene_graph: SceneGraph) -> ValidationResult:
        payload = self.client.generate_json(
            system_prompt=COUNTERFACTUAL_VQA_VALIDATION_SYSTEM_PROMPT,
            user_text=self._build_validation_user_text(item=item, row=row, scene_graph=scene_graph),
            image_paths=[],
            max_output_tokens=min(self.max_output_tokens, 4000),
        )
        validation = _coerce_validation_payload(payload)
        local_reasons = self._local_invalid_reasons(item)
        if local_reasons:
            reason = validation.reason
            local_reason = "; ".join(local_reasons)
            if reason:
                reason = f"{reason} Local filter: {local_reason}"
            else:
                reason = f"Local filter: {local_reason}"
            return ValidationResult(
                is_valid=False,
                priority=validation.priority,
                quality_flags=_merge_unique(validation.quality_flags, ["local_filter_rejected"]),
                reason=reason,
            )
        return validation

    def _local_invalid_reasons(self, item: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        question = str(item.get("question", "")).strip().lower()
        if any(pattern in question for pattern in BROAD_QUESTION_PATTERNS):
            reasons.append("question is too broad")
        if any(pattern in question for pattern in IMAGE_DEPENDENT_PATTERNS):
            reasons.append("question appears to require image-specific visibility/quality judgment")
        if item.get("answer_type") == "multiple_choice":
            choices = item.get("choices") if isinstance(item.get("choices"), list) else []
            if len(choices) < 2:
                reasons.append("multiple-choice item has fewer than two choices")
            elif not _answer_in_choices(item.get("answer"), choices):
                reasons.append("multiple-choice choices do not include the answer")
        return reasons

    def _merge_validation(self, *, item: dict[str, Any], validation: ValidationResult) -> dict[str, Any]:
        merged = dict(item)
        flags = _merge_unique(item.get("quality_flags", []), validation.quality_flags)
        if validation.priority:
            flags = _merge_unique(flags, [validation.priority])
        merged["quality_flags"] = flags
        return merged

    def _select_items(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        deduped: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for item in items:
            key = (_normalize_for_match(item.get("question")), _normalize_for_match(_answer_to_text(item.get("answer"))))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
        selected = sorted(deduped, key=_item_sort_key)[: self.max_questions_per_row]
        renumbered: list[dict[str, Any]] = []
        for index, item in enumerate(selected, start=1):
            updated = dict(item)
            updated["question_id"] = (
                f"{updated['testcase_id']}__{updated['source_row_id']}__q{index:02d}"
            )
            renumbered.append(updated)
        return renumbered


def _coerce_validation_payload(payload: Any) -> ValidationResult:
    if not isinstance(payload, dict):
        return ValidationResult(
            is_valid=False,
            priority="",
            quality_flags=[],
            reason="Validator returned non-dict JSON.",
        )
    verdict = str(payload.get("verdict", "")).strip().lower()
    is_valid = _coerce_bool(payload.get("is_valid"), default=(verdict == "keep"))
    requires_image = _coerce_bool(payload.get("requires_image_to_answer"), default=False)
    answer_unique = _coerce_bool(payload.get("answer_is_unique"), default=True)
    targets_clause = _coerce_bool(payload.get("question_targets_counterfactual_or_exact_clause"), default=True)
    choices_valid = _coerce_bool(payload.get("choices_are_valid"), default=True)
    if verdict == "drop":
        is_valid = False
    is_valid = bool(is_valid and not requires_image and answer_unique and targets_clause and choices_valid)
    priority = _normalize_priority(payload.get("priority"))
    quality_flags = _normalize_quality_flags(payload.get("quality_flags"))
    if priority:
        quality_flags = _merge_unique(quality_flags, [priority])
    if requires_image:
        quality_flags = _merge_unique(quality_flags, ["requires_image_to_answer"])
    return ValidationResult(
        is_valid=is_valid,
        priority=priority,
        quality_flags=quality_flags,
        reason=_clean_text(payload.get("reason")),
    )


def _normalize_answer_type(value: Any, *, question: str, choices: list[str], answer: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "replacement": "part_replacement",
        "transformed_part": "part_replacement",
        "spatial_relation": "relation",
        "yes_no": "binary",
        "boolean": "binary",
        "choice": "multiple_choice",
        "multiplechoice": "multiple_choice",
        "ocr": "text",
    }
    text = aliases.get(text, text)
    if text in ANSWER_TYPES:
        return text
    if choices:
        return "multiple_choice"
    answer_text = _normalize_for_match(_answer_to_text(answer))
    if answer_text in {"yes", "no", "true", "false"}:
        return "binary"
    if re.search(r"\bhow many\b|\bnumber of\b", question.lower()):
        return "count"
    return "attribute"


def _normalize_priority(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text if text in PRIORITY_FLAGS else ""


def _normalize_quality_flags(value: Any) -> list[str]:
    flags: list[str] = []
    for item in _as_list(value):
        text = str(item or "").strip().lower().replace("-", "_").replace(" ", "_")
        if text:
            flags.append(text)
    return _merge_unique([], flags)


def _normalize_choices(value: Any) -> list[str]:
    choices = [_clean_text(item) for item in _as_list(value)]
    choices = [item for item in choices if item]
    return _merge_unique([], choices)[:6]


def _normalize_acceptable_answers(value: Any, *, answer: Any) -> list[str]:
    answers = [_clean_text(item) for item in _as_list(value)]
    answers = [item for item in answers if item]
    answer_text = _answer_to_text(answer)
    if answer_text and not any(_normalize_for_match(item) == _normalize_for_match(answer_text) for item in answers):
        answers.insert(0, answer_text)
    return _merge_unique([], answers)


def _normalize_graph_refs(value: Any, scene_graph: SceneGraph) -> tuple[list[str], list[str]]:
    valid_refs = {node.id for node in scene_graph.nodes} | {edge.id for edge in scene_graph.edges}
    refs: list[str] = []
    for raw_ref in _as_list(value):
        text = str(raw_ref or "").strip()
        if not text:
            continue
        if text in valid_refs:
            refs.append(text)
            continue
        matches = [ref for ref in valid_refs if re.search(rf"(?<![A-Za-z0-9_]){re.escape(ref)}(?![A-Za-z0-9_])", text)]
        refs.extend(matches)
    refs = _merge_unique([], refs)
    if refs:
        return refs, []
    fallback_refs = [
        node.id
        for node in scene_graph.nodes
        if str(node.polarity).upper() in {"OOD", "ANTIFACT"}
    ]
    fallback_refs.extend(
        edge.id
        for edge in scene_graph.edges
        if str(edge.polarity).upper() in {"OOD", "ANTIFACT"}
    )
    fallback_refs = _merge_unique([], fallback_refs)
    if fallback_refs:
        return fallback_refs, ["inferred_graph_refs"]
    return [], ["missing_graph_refs"]


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        if "," in stripped:
            return [part.strip() for part in stripped.split(",")]
        return [stripped]
    return [value]


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip())


def _clean_question(value: Any) -> str:
    question = _clean_text(value)
    if not question:
        return ""
    if not question.endswith("?"):
        question = f"{question}?"
    return question


def _is_blank_answer(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    if isinstance(value, list) and not value:
        return True
    return False


def _answer_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (str, int, float)):
        return _clean_text(value)
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _answer_in_choices(answer: Any, choices: list[str]) -> bool:
    answer_text = _normalize_for_match(_answer_to_text(answer))
    return any(_normalize_for_match(choice) == answer_text for choice in choices)


def _normalize_for_match(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _merge_unique(base: list[Any], additions: list[Any]) -> list[Any]:
    merged: list[Any] = []
    seen: set[str] = set()
    for item in [*base, *additions]:
        text = str(item or "").strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        merged.append(text)
        seen.add(key)
    return merged


def _coerce_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "yes", "y", "1", "keep", "valid"}:
        return True
    if text in {"false", "no", "n", "0", "drop", "invalid"}:
        return False
    return default


def _fallback_counterfactual_point(scene_graph: SceneGraph) -> str:
    final_summary = (scene_graph.raw.get("reasoning_trace") or {}).get("final_summary") or {}
    return _clean_text(final_summary.get("final_interpretation") or scene_graph.caption)


def _question_id(*, row: BenchmarkRow, index: int) -> str:
    return f"{row.testcase_id}__{row.row_id}__q{index:02d}"


def _item_sort_key(item: dict[str, Any]) -> tuple[int, int, int, str]:
    flags = [str(flag) for flag in item.get("quality_flags", [])]
    priority = min((PRIORITY_RANK.get(flag, 99) for flag in flags), default=99)
    answer_rank = ANSWER_TYPE_RANK.get(str(item.get("answer_type", "")), 99)
    question = str(item.get("question", ""))
    return (priority, answer_rank, len(question), question)
