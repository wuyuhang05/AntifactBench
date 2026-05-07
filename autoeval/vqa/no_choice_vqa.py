from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from autoeval.common.json_utils import to_jsonable
from autoeval.data.benchmark_loader import BenchmarkRow
from autoeval.data.scene_graph_loader import (
    SceneGraph,
    scene_graph_counterfactual_focus_block,
    scene_graph_prompt_block,
)
from autoeval.vqa.counterfactual_vqa_eval import (
    _extract_count_values,
    _normalize_phrase,
    _phrase_answer_matches,
    _text_answer_matches,
)
from prompts.vqa.no_choice_vqa_eval import NO_CHOICE_VQA_EVAL_SYSTEM_PROMPT
from prompts.vqa.no_choice_vqa_generation import NO_CHOICE_VQA_GENERATION_SYSTEM_PROMPT
from prompts.vqa.no_choice_vqa_semantic_judge import NO_CHOICE_VQA_SEMANTIC_JUDGE_SYSTEM_PROMPT
from prompts.vqa.no_choice_vqa_validation import NO_CHOICE_VQA_VALIDATION_SYSTEM_PROMPT


ANSWER_TYPES = (
    "count",
    "material",
    "color",
    "attribute",
    "relation",
    "replacement",
    "text",
)

OBLIGATION_TYPES = (
    "replacement",
    "material",
    "region_composition",
    "relation",
    "absence",
    "text_symbol",
    "count",
    "attribute",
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
    "replacement": 1,
    "relation": 2,
    "color": 3,
    "attribute": 4,
}

OBLIGATION_TYPE_RANK = {
    "replacement": 0,
    "material": 0,
    "region_composition": 1,
    "relation": 2,
    "absence": 2,
    "text_symbol": 2,
    "count": 3,
    "attribute": 4,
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
    "where is the counterfactual point",
    "what is the counterfactual point",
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

NEGATION_WORDS = {"not", "no", "without", "none", "never"}
UNCERTAIN_ANSWERS = {"uncertain", "unknown", "cannot tell", "can't tell", "not sure"}


class JSONLLMClient(Protocol):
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
class NoChoiceValidationResult:
    is_valid: bool
    priority: str
    quality_flags: list[str]
    reason: str


class NoChoiceVQAGenerator:
    """Generate no-choice counterfactual VQA items from caption + scene graph."""

    def __init__(
        self,
        client: JSONLLMClient,
        *,
        max_questions_per_row: int = 3,
        validate_items: bool = True,
        max_output_tokens: int = 8000,
    ) -> None:
        self.client = client
        self.max_questions_per_row = None if int(max_questions_per_row) <= 0 else int(max_questions_per_row)
        self.validate_items = bool(validate_items)
        self.max_output_tokens = int(max_output_tokens)

    def generate_for_row(self, *, row: BenchmarkRow, scene_graph: SceneGraph) -> list[dict[str, Any]]:
        self._ensure_client_available()

        payload = self.client.generate_json(
            system_prompt=NO_CHOICE_VQA_GENERATION_SYSTEM_PROMPT,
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
            kept.append(_strip_internal_fields(item))
        return self._select_items(kept)

    def _ensure_client_available(self) -> None:
        available = getattr(self.client, "available", None)
        if callable(available) and not bool(available()):
            raise RuntimeError("No-choice VQA generation requires an available text LLM client.")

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
            f"Question budget: {self._question_budget_text()}\n\n"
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
            "Validate this generated no-choice VQA item. Use only the caption and scene graph text.\n\n"
            "Caption:\n"
            f"{row.caption or scene_graph.caption}\n\n"
            "Scene graph:\n"
            f"{scene_graph_prompt_block(scene_graph)}\n\n"
            f"{scene_graph_counterfactual_focus_block(scene_graph)}\n\n"
            "VQA item:\n"
            f"{json.dumps(to_jsonable(_strip_internal_fields(item)), ensure_ascii=True, sort_keys=True)}\n"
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
            if not raw_items and _looks_like_vqa_item(payload):
                raw_items = [payload]
        elif isinstance(payload, list):
            raw_items = payload

        items: list[dict[str, Any]] = []
        for index, raw_item in enumerate(raw_items if isinstance(raw_items, list) else [], start=1):
            item = self._coerce_item(raw_item, row=row, scene_graph=scene_graph, index=index)
            if item is not None:
                items.append(item)
        return items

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

        answer_type = _normalize_answer_type(raw_item.get("answer_type"), question=question, answer=answer)
        if answer_type not in ANSWER_TYPES:
            answer_type = "attribute"
        acceptable_answers = _normalize_acceptable_answers(raw_item.get("acceptable_answers"), answer=answer)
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

        obligation_type = _normalize_obligation_type(raw_item.get("obligation_type"), answer_type=answer_type)
        closed_candidate = _coerce_bool(raw_item.get("closed_candidate"), default=False)
        if not closed_candidate and _looks_like_closed_candidate_question(question):
            closed_candidate = True
        raw_had_choices = bool(_as_list(raw_item.get("choices")))
        if raw_had_choices:
            quality_flags = _merge_unique(quality_flags, ["choices_stripped"])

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
            "answer": answer,
            "acceptable_answers": acceptable_answers,
            "obligation_type": obligation_type,
            "closed_candidate": closed_candidate,
            "counterfactual_point": counterfactual_point,
            "graph_refs": graph_refs,
            "rationale": rationale,
            "quality_flags": quality_flags,
            "_raw_had_choices": raw_had_choices,
        }

    def _validate_item(self, *, item: dict[str, Any], row: BenchmarkRow, scene_graph: SceneGraph) -> NoChoiceValidationResult:
        payload = self.client.generate_json(
            system_prompt=NO_CHOICE_VQA_VALIDATION_SYSTEM_PROMPT,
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
            return NoChoiceValidationResult(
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
        if item.get("_raw_had_choices"):
            reasons.append("generated item included choices")
        if _is_binary_answer(item.get("answer")):
            reasons.append("avoidable binary answer")
        closed_candidate = bool(item.get("closed_candidate"))
        if closed_candidate and not _looks_like_closed_candidate_question(question):
            reasons.append("closed_candidate item is not a comparison or closed-candidate selection")
        if not closed_candidate and _question_mentions_answer(item):
            reasons.append("open-answer question leaks the answer")
        return reasons

    def _merge_validation(self, *, item: dict[str, Any], validation: NoChoiceValidationResult) -> dict[str, Any]:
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
        selected = sorted(deduped, key=_item_sort_key)
        if self.max_questions_per_row is not None:
            selected = selected[: self.max_questions_per_row]
        renumbered: list[dict[str, Any]] = []
        for index, item in enumerate(selected, start=1):
            updated = _strip_internal_fields(dict(item))
            updated["question_id"] = f"{updated['testcase_id']}__{updated['source_row_id']}__q{index:02d}"
            renumbered.append(updated)
        return renumbered

    def _question_budget_text(self) -> str:
        if self.max_questions_per_row is None:
            return "no fixed limit; generate all high-quality non-redundant items"
        return str(self.max_questions_per_row)


def load_no_choice_vqa_jsonl(path: str | Path, *, max_items: int | None = None) -> list[dict[str, Any]]:
    if max_items is not None and int(max_items) <= 0:
        return []
    items: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            items.append(json.loads(line))
            if max_items is not None and len(items) >= int(max_items):
                break
    return items


def build_no_choice_vqa_eval_user_text(item: dict[str, Any]) -> str:
    question = _clean_text(item.get("question"))
    return f"Question: {question}"


def build_semantic_judge_user_text(*, item: dict[str, Any], prediction: dict[str, Any]) -> str:
    return (
        f"Question: {_clean_text(item.get('question'))}\n"
        f"Answer type: {_clean_text(item.get('answer_type'))}\n"
        f"Reference answer: {_answer_to_text(item.get('answer'))}\n"
        f"Acceptable answers: {json.dumps(_reference_answers(item), ensure_ascii=True)}\n"
        f"Predicted answer: {_clean_text(prediction.get('answer'))}\n"
    )


class NoChoiceVQAEvaluator:
    def __init__(
        self,
        client: JSONLLMClient,
        *,
        semantic_client: JSONLLMClient | None = None,
        max_output_tokens: int = 800,
        semantic_max_output_tokens: int = 600,
    ) -> None:
        self.client = client
        self.semantic_client = semantic_client
        self.max_output_tokens = int(max_output_tokens)
        self.semantic_max_output_tokens = int(semantic_max_output_tokens)

    def evaluate_item(self, item: dict[str, Any]) -> dict[str, Any]:
        self._ensure_client_available()
        image_path = str(item.get("image_path", "")).strip()
        if not image_path:
            raise RuntimeError(f"No-choice VQA item {item.get('question_id')} is missing image_path.")
        payload = self.client.generate_json(
            system_prompt=NO_CHOICE_VQA_EVAL_SYSTEM_PROMPT,
            user_text=build_no_choice_vqa_eval_user_text(item),
            image_paths=[image_path],
            max_output_tokens=self.max_output_tokens,
        )
        prediction = normalize_no_choice_vqa_prediction(payload)
        score = score_no_choice_prediction(
            item=item,
            prediction=prediction,
            semantic_client=self.semantic_client,
            semantic_max_output_tokens=self.semantic_max_output_tokens,
        )
        return build_no_choice_eval_record(
            item=item,
            prediction=prediction,
            score=score,
            is_error=False,
        )

    def _ensure_client_available(self) -> None:
        available = getattr(self.client, "available", None)
        if callable(available) and not bool(available()):
            raise RuntimeError("No-choice VQA eval requires an available vision LLM client.")


def normalize_no_choice_vqa_prediction(payload: Any) -> dict[str, Any]:
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        payload = payload[0]
    if not isinstance(payload, dict):
        raise RuntimeError("No-choice VQA evaluator did not return a JSON object.")
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    return {
        "answer": _clean_text(payload.get("answer")),
        "confidence": round(confidence, 4),
        "raw_response": payload,
    }


def score_no_choice_prediction(
    *,
    item: dict[str, Any],
    prediction: dict[str, Any],
    semantic_client: JSONLLMClient | None = None,
    semantic_max_output_tokens: int = 600,
) -> dict[str, Any]:
    strict_correct, strict_reason = _strict_rule_match(item=item, prediction=prediction)
    semantic_correct = strict_correct
    semantic_reason = "strict_match" if strict_correct else strict_reason
    semantic_payload: dict[str, Any] | list[Any] | None = None

    if not strict_correct and _can_use_semantic_judge(item=item, prediction=prediction, client=semantic_client):
        semantic_payload = semantic_client.generate_json(  # type: ignore[union-attr]
            system_prompt=NO_CHOICE_VQA_SEMANTIC_JUDGE_SYSTEM_PROMPT,
            user_text=build_semantic_judge_user_text(item=item, prediction=prediction),
            image_paths=[],
            max_output_tokens=semantic_max_output_tokens,
        )
        semantic_correct, semantic_reason = _coerce_semantic_judge_payload(semantic_payload)

    return {
        "strict_correct": bool(strict_correct),
        "semantic_correct": bool(strict_correct or semantic_correct),
        "match_reason": strict_reason if strict_correct else semantic_reason,
        "strict_match_reason": strict_reason,
        "semantic_judge": semantic_payload,
    }


def _strict_rule_match(*, item: dict[str, Any], prediction: dict[str, Any]) -> tuple[bool, str]:
    answer_type = str(item.get("answer_type", "")).strip()
    references = _reference_answers(item)
    predicted_answer = _clean_text(prediction.get("answer"))
    if not predicted_answer or _is_uncertain_answer(predicted_answer):
        return False, "uncertain_or_blank_prediction"

    if answer_type == "count":
        pred_numbers = _extract_count_values(predicted_answer)
        ref_numbers: set[int] = set()
        for reference in references:
            ref_numbers.update(_extract_count_values(reference))
        if pred_numbers and ref_numbers and pred_numbers.intersection(ref_numbers):
            return True, "count_matches_reference"
        return False, "count_mismatch"

    if answer_type == "text":
        if any(_text_answer_matches(predicted_answer, reference) for reference in references):
            return True, "text_matches_reference"
        return False, "text_mismatch"

    if any(_phrase_answer_matches(predicted_answer, reference) for reference in references):
        return True, "answer_matches_reference"
    return False, "answer_mismatch"


def _can_use_semantic_judge(
    *,
    item: dict[str, Any],
    prediction: dict[str, Any],
    client: JSONLLMClient | None,
) -> bool:
    if client is None:
        return False
    available = getattr(client, "available", None)
    if callable(available) and not bool(available()):
        return False
    answer_type = str(item.get("answer_type", "")).strip()
    if answer_type in {"count", "text"}:
        return False
    predicted_answer = _clean_text(prediction.get("answer"))
    if not predicted_answer or _is_uncertain_answer(predicted_answer):
        return False
    return not _prediction_negates_any_reference(predicted_answer, _reference_answers(item))


def _coerce_semantic_judge_payload(payload: Any) -> tuple[bool, str]:
    if not isinstance(payload, dict):
        return False, "semantic_judge_invalid"
    label = str(payload.get("label", "")).strip().lower()
    equivalent = _coerce_bool(payload.get("equivalent"), default=(label == "equivalent"))
    if label == "not_equivalent":
        equivalent = False
    if equivalent:
        return True, "semantic_equivalent"
    if label == "uncertain":
        return False, "semantic_uncertain"
    return False, "semantic_not_equivalent"


def build_no_choice_eval_record(
    *,
    item: dict[str, Any],
    prediction: dict[str, Any] | None,
    score: dict[str, Any],
    is_error: bool,
    error: str | None = None,
) -> dict[str, Any]:
    prediction = prediction or {}
    strict_correct = bool(score.get("strict_correct")) and not bool(is_error)
    semantic_correct = bool(score.get("semantic_correct")) and not bool(is_error)
    return {
        "source_row_id": item.get("source_row_id"),
        "source_pair_id": item.get("source_pair_id"),
        "testcase_id": item.get("testcase_id"),
        "image_path": item.get("image_path"),
        "question_id": item.get("question_id"),
        "question": item.get("question"),
        "answer_type": item.get("answer_type"),
        "obligation_type": item.get("obligation_type"),
        "closed_candidate": bool(item.get("closed_candidate")),
        "answer": item.get("answer"),
        "acceptable_answers": item.get("acceptable_answers", []),
        "quality_flags": item.get("quality_flags", []),
        "prediction_answer": prediction.get("answer"),
        "confidence": prediction.get("confidence"),
        "raw_response": prediction.get("raw_response"),
        "strict_correct": strict_correct,
        "semantic_correct": semantic_correct,
        "is_correct": semantic_correct,
        "strict_score": 1 if strict_correct else 0,
        "semantic_score": 1 if semantic_correct else 0,
        "score": 1 if semantic_correct else 0,
        "match_reason": score.get("match_reason"),
        "strict_match_reason": score.get("strict_match_reason"),
        "semantic_judge": score.get("semantic_judge"),
        "is_error": bool(is_error),
        "error": error,
    }


def build_no_choice_error_record(item: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    return build_no_choice_eval_record(
        item=item,
        prediction=None,
        score={
            "strict_correct": False,
            "semantic_correct": False,
            "match_reason": "error",
            "strict_match_reason": "error",
            "semantic_judge": None,
        },
        is_error=True,
        error=f"{type(exc).__name__}: {exc}",
    )


def summarize_no_choice_vqa_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    valid_records = [record for record in records if not record.get("is_error")]
    error_total = total - len(valid_records)
    strict_correct = sum(int(bool(record.get("strict_correct"))) for record in records)
    semantic_correct = sum(int(bool(record.get("semantic_correct"))) for record in records)
    valid_strict_correct = sum(int(bool(record.get("strict_correct"))) for record in valid_records)
    valid_semantic_correct = sum(int(bool(record.get("semantic_correct"))) for record in valid_records)
    return {
        "total": total,
        "valid_total": len(valid_records),
        "error_total": error_total,
        "strict_correct": strict_correct,
        "semantic_correct": semantic_correct,
        "strict_accuracy": strict_correct / total if total else 0.0,
        "semantic_accuracy": semantic_correct / total if total else 0.0,
        "strict_accuracy_excluding_errors": valid_strict_correct / len(valid_records) if valid_records else 0.0,
        "semantic_accuracy_excluding_errors": valid_semantic_correct / len(valid_records) if valid_records else 0.0,
        "answer_type_counts": dict(sorted(Counter(str(record.get("answer_type") or "unknown") for record in records).items())),
        "obligation_type_counts": dict(sorted(Counter(str(record.get("obligation_type") or "unknown") for record in records).items())),
        "by_answer_type": _summarize_buckets(records, lambda record: str(record.get("answer_type") or "unknown")),
        "by_obligation_type": _summarize_buckets(records, lambda record: str(record.get("obligation_type") or "unknown")),
        "closed_candidate_vs_open_answer": _summarize_buckets(
            records,
            lambda record: "closed_candidate" if record.get("closed_candidate") else "open_answer",
        ),
    }


def _summarize_buckets(records: list[dict[str, Any]], key_fn) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(key_fn(record), []).append(record)
    return {key: _bucket_metrics(items) for key, items in sorted(grouped.items())}


def _bucket_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    valid = [record for record in records if not record.get("is_error")]
    strict_correct = sum(int(bool(record.get("strict_correct"))) for record in records)
    semantic_correct = sum(int(bool(record.get("semantic_correct"))) for record in records)
    valid_strict_correct = sum(int(bool(record.get("strict_correct"))) for record in valid)
    valid_semantic_correct = sum(int(bool(record.get("semantic_correct"))) for record in valid)
    return {
        "total": total,
        "valid_total": len(valid),
        "error_total": total - len(valid),
        "strict_correct": strict_correct,
        "semantic_correct": semantic_correct,
        "strict_accuracy": strict_correct / total if total else 0.0,
        "semantic_accuracy": semantic_correct / total if total else 0.0,
        "strict_accuracy_excluding_errors": valid_strict_correct / len(valid) if valid else 0.0,
        "semantic_accuracy_excluding_errors": valid_semantic_correct / len(valid) if valid else 0.0,
    }


def _coerce_validation_payload(payload: Any) -> NoChoiceValidationResult:
    if not isinstance(payload, dict):
        return NoChoiceValidationResult(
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
    leaks_answer = _coerce_bool(payload.get("question_leaks_answer"), default=False)
    closed_candidate_valid = _coerce_bool(payload.get("closed_candidate_is_valid"), default=True)
    has_choices = _coerce_bool(payload.get("has_choices"), default=False)
    if verdict == "drop":
        is_valid = False
    is_valid = bool(
        is_valid
        and not requires_image
        and answer_unique
        and targets_clause
        and not has_choices
        and (not leaks_answer or closed_candidate_valid)
    )
    priority = _normalize_priority(payload.get("priority"))
    quality_flags = _normalize_quality_flags(payload.get("quality_flags"))
    if priority:
        quality_flags = _merge_unique(quality_flags, [priority])
    if requires_image:
        quality_flags = _merge_unique(quality_flags, ["requires_image_to_answer"])
    if leaks_answer:
        quality_flags = _merge_unique(quality_flags, ["question_leaks_answer"])
    return NoChoiceValidationResult(
        is_valid=is_valid,
        priority=priority,
        quality_flags=quality_flags,
        reason=_clean_text(payload.get("reason")),
    )


def _normalize_answer_type(value: Any, *, question: str, answer: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "part_replacement": "replacement",
        "transformed_part": "replacement",
        "spatial_relation": "relation",
        "ocr": "text",
        "exact_text": "text",
        "text_symbol": "text",
        "multiple_choice": "attribute",
        "choice": "attribute",
        "yes_no": "attribute",
        "boolean": "attribute",
    }
    text = aliases.get(text, text)
    if text in ANSWER_TYPES:
        return text
    if re.search(r"\bhow many\b|\bnumber of\b", question.lower()):
        return "count"
    answer_text = _normalize_for_match(_answer_to_text(answer))
    if re.fullmatch(r"-?\d+", answer_text):
        return "count"
    return "attribute"


def _normalize_obligation_type(value: Any, *, answer_type: str) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "part_replacement": "replacement",
        "transformed_part": "replacement",
        "composition": "region_composition",
        "region_composition_shape": "region_composition",
        "negation": "absence",
        "missing": "absence",
        "exclusive_region": "absence",
        "exact_text": "text_symbol",
        "text": "text_symbol",
        "ocr": "text_symbol",
        "spatial_relation": "relation",
    }
    text = aliases.get(text, text)
    if text in OBLIGATION_TYPES:
        return text
    if answer_type == "replacement":
        return "replacement"
    if answer_type == "material":
        return "material"
    if answer_type == "text":
        return "text_symbol"
    if answer_type == "count":
        return "count"
    if answer_type == "relation":
        return "relation"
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


def _reference_answers(item: dict[str, Any]) -> list[str]:
    references = [_answer_to_text(item.get("answer"))]
    acceptable = item.get("acceptable_answers")
    if isinstance(acceptable, list):
        references.extend(_answer_to_text(value) for value in acceptable)
    elif acceptable is not None:
        references.append(_answer_to_text(acceptable))
    return [reference for reference in _merge_unique([], references) if reference]


def _question_mentions_answer(item: dict[str, Any]) -> bool:
    question_norm = f" {_normalize_phrase(item.get('question'))} "
    if not question_norm.strip():
        return False
    for answer in _reference_answers(item):
        answer_norm = _normalize_phrase(answer)
        if not answer_norm or answer_norm in {"yes", "no", "true", "false"}:
            continue
        if f" {answer_norm} " in question_norm:
            return True
    return False


def _prediction_negates_any_reference(prediction: str, references: list[str]) -> bool:
    pred_tokens = _normalize_phrase(prediction).split()
    if not pred_tokens:
        return False
    for reference in references:
        ref_tokens = _normalize_phrase(reference).split()
        if not ref_tokens:
            continue
        for index in range(0, max(0, len(pred_tokens) - len(ref_tokens) + 1)):
            if pred_tokens[index : index + len(ref_tokens)] != ref_tokens:
                continue
            window = pred_tokens[max(0, index - 3) : index]
            if any(token in NEGATION_WORDS for token in window):
                return True
    return False


def _looks_like_vqa_item(payload: dict[str, Any]) -> bool:
    return any(key in payload for key in ("question", "answer", "answer_type"))


def _looks_like_closed_candidate_question(question: str) -> bool:
    text = str(question or "").strip().lower()
    if not text.startswith(("which ", "what ")):
        return False
    return bool(
        re.search(r"\b(or|larger|smaller|bigger|closer|farther|left|right|front|behind|higher|lower)\b", text)
        or re.search(r"\bwhich of\b", text)
    )


def _is_binary_answer(value: Any) -> bool:
    text = _normalize_for_match(_answer_to_text(value))
    return text in {"yes", "no", "true", "false"}


def _is_uncertain_answer(value: Any) -> bool:
    text = _normalize_for_match(value)
    return text in UNCERTAIN_ANSWERS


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


def _item_sort_key(item: dict[str, Any]) -> tuple[int, int, int, int, str]:
    flags = [str(flag) for flag in item.get("quality_flags", [])]
    priority = min((PRIORITY_RANK.get(flag, 99) for flag in flags), default=99)
    obligation_rank = OBLIGATION_TYPE_RANK.get(str(item.get("obligation_type", "")), 99)
    answer_rank = ANSWER_TYPE_RANK.get(str(item.get("answer_type", "")), 99)
    question = str(item.get("question", ""))
    return (priority, obligation_rank, answer_rank, len(question), question)


def _strip_internal_fields(item: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if not str(key).startswith("_")}
