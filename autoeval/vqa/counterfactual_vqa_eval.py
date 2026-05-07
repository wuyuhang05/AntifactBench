from __future__ import annotations

import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

from prompts.vqa.counterfactual_vqa_eval import COUNTERFACTUAL_VQA_EVAL_SYSTEM_PROMPT


class VQAEvalLLMClient(Protocol):
    def available(self) -> bool: ...

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_text: str,
        image_paths: list[str] | None = None,
        max_output_tokens: int | None = None,
    ) -> dict[str, Any] | list[Any] | None: ...


NUMBER_WORDS = {
    "zero": 0,
    "none": 0,
    "no": 0,
    "one": 1,
    "a": 1,
    "an": 1,
    "single": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
}
YES_VALUES = {"yes", "true", "present", "correct", "right", "y"}
NO_VALUES = {"no", "false", "absent", "incorrect", "wrong", "n"}
ARTICLES = {"a", "an", "the"}
NEGATION_WORDS = {"not", "no", "without", "none", "never"}


def load_vqa_jsonl(path: str | Path, *, max_items: int | None = None) -> list[dict[str, Any]]:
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


def build_vqa_eval_user_text(item: dict[str, Any]) -> str:
    question_id = str(item.get("question_id", "")).strip()
    answer_type = str(item.get("answer_type", "")).strip()
    question = str(item.get("question", "")).strip()
    choices = _coerce_string_list(item.get("choices"))
    lines = [
        f"Question ID: {question_id}",
        f"Answer type: {answer_type}",
        f"Question: {question}",
        "",
    ]
    if choices:
        lines.append("Answer choices:")
        for index, choice in enumerate(choices):
            label = chr(ord("A") + index)
            lines.append(f"{label}. {choice}")
        lines.append("")
        lines.append("Select exactly one answer choice and copy its text into selected_choice.")
    else:
        lines.append("Answer choices: []")
        lines.append("Answer briefly in the answer field and set selected_choice to null.")
    return "\n".join(lines).strip()


class CounterfactualVQAEvaluator:
    def __init__(self, client: VQAEvalLLMClient, *, max_output_tokens: int = 800) -> None:
        self.client = client
        self.max_output_tokens = int(max_output_tokens)

    def evaluate_item(self, item: dict[str, Any]) -> dict[str, Any]:
        self._ensure_client_available()
        image_path = str(item.get("image_path", "")).strip()
        if not image_path:
            raise RuntimeError(f"VQA item {item.get('question_id')} is missing image_path.")
        payload = self.client.generate_json(
            system_prompt=COUNTERFACTUAL_VQA_EVAL_SYSTEM_PROMPT,
            user_text=build_vqa_eval_user_text(item),
            image_paths=[image_path],
            max_output_tokens=self.max_output_tokens,
        )
        prediction = normalize_vqa_prediction(payload)
        is_correct, match_reason = score_vqa_prediction(item=item, prediction=prediction)
        return build_eval_record(
            item=item,
            prediction=prediction,
            is_correct=is_correct,
            match_reason=match_reason,
            is_error=False,
        )

    def _ensure_client_available(self) -> None:
        available = getattr(self.client, "available", None)
        if callable(available) and not bool(available()):
            raise RuntimeError("Counterfactual VQA eval requires an available vision LLM client.")


def normalize_vqa_prediction(payload: Any) -> dict[str, Any]:
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        payload = payload[0]
    if not isinstance(payload, dict):
        raise RuntimeError("VQA evaluator did not return a JSON object.")
    answer = _clean_text(payload.get("answer"))
    selected_choice = payload.get("selected_choice")
    if selected_choice is not None:
        selected_choice = _clean_text(selected_choice)
        if not selected_choice:
            selected_choice = None
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    return {
        "question_id": _clean_text(payload.get("question_id")),
        "answer": answer,
        "selected_choice": selected_choice,
        "confidence": round(confidence, 4),
        "raw_response": payload,
    }


def score_vqa_prediction(*, item: dict[str, Any], prediction: dict[str, Any]) -> tuple[bool, str]:
    answer_type = str(item.get("answer_type", "")).strip()
    references = _reference_answers(item)
    predicted_answer = _clean_text(prediction.get("answer"))
    selected_choice = prediction.get("selected_choice")
    if selected_choice is not None:
        selected_choice = _clean_text(selected_choice)

    if answer_type == "multiple_choice":
        choices = _coerce_string_list(item.get("choices"))
        predicted_choice = _choice_from_prediction(selected_choice or predicted_answer, choices)
        if not predicted_choice:
            return False, "no_selected_choice"
        if _matches_any_reference(predicted_choice, references, mode="phrase"):
            return True, "selected_choice_matches_reference"
        return False, "selected_choice_mismatch"

    if answer_type == "count":
        pred_numbers = _extract_count_values(predicted_answer)
        ref_numbers: set[int] = set()
        for reference in references:
            ref_numbers.update(_extract_count_values(reference))
        if pred_numbers and ref_numbers and pred_numbers.intersection(ref_numbers):
            return True, "count_matches_reference"
        return False, "count_mismatch"

    if answer_type == "binary":
        pred_binary = _parse_binary(predicted_answer)
        ref_binary = {_parse_binary(reference) for reference in references}
        ref_binary.discard(None)
        if pred_binary is not None and pred_binary in ref_binary:
            return True, "binary_matches_reference"
        return False, "binary_mismatch"

    if answer_type == "text":
        if _matches_any_reference(predicted_answer, references, mode="text"):
            return True, "text_matches_reference"
        return False, "text_mismatch"

    if _matches_any_reference(predicted_answer, references, mode="phrase"):
        return True, "answer_matches_reference"
    return False, "answer_mismatch"


def build_eval_record(
    *,
    item: dict[str, Any],
    prediction: dict[str, Any] | None,
    is_correct: bool,
    match_reason: str,
    is_error: bool,
    error: str | None = None,
) -> dict[str, Any]:
    prediction = prediction or {}
    return {
        "source_row_id": item.get("source_row_id"),
        "source_pair_id": item.get("source_pair_id"),
        "testcase_id": item.get("testcase_id"),
        "image_path": item.get("image_path"),
        "question_id": item.get("question_id"),
        "question": item.get("question"),
        "answer_type": item.get("answer_type"),
        "choices": item.get("choices", []),
        "answer": item.get("answer"),
        "acceptable_answers": item.get("acceptable_answers", []),
        "quality_flags": item.get("quality_flags", []),
        "prediction_answer": prediction.get("answer"),
        "selected_choice": prediction.get("selected_choice"),
        "confidence": prediction.get("confidence"),
        "raw_response": prediction.get("raw_response"),
        "is_correct": bool(is_correct) and not bool(is_error),
        "score": 1 if bool(is_correct) and not bool(is_error) else 0,
        "match_reason": match_reason,
        "is_error": bool(is_error),
        "error": error,
    }


def build_error_record(item: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    return build_eval_record(
        item=item,
        prediction=None,
        is_correct=False,
        match_reason="error",
        is_error=True,
        error=f"{type(exc).__name__}: {exc}",
    )


def summarize_vqa_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    error_total = sum(int(bool(record.get("is_error"))) for record in records)
    valid_records = [record for record in records if not record.get("is_error")]
    correct = sum(int(bool(record.get("is_correct"))) for record in records)
    valid_correct = sum(int(bool(record.get("is_correct"))) for record in valid_records)
    by_answer_type = _summarize_buckets(records, lambda record: str(record.get("answer_type") or "unknown"))
    by_mode = _summarize_buckets(
        records,
        lambda record: "multiple_choice" if record.get("answer_type") == "multiple_choice" else "open_ended",
    )
    by_pair = _summarize_buckets(records, lambda record: str(record.get("source_pair_id") or record.get("testcase_id") or "unknown"))
    flag_records: list[tuple[str, dict[str, Any]]] = []
    for record in records:
        flags = record.get("quality_flags")
        if not isinstance(flags, list) or not flags:
            flag_records.append(("none", record))
            continue
        for flag in flags:
            flag_records.append((str(flag), record))
    by_quality_flag = _summarize_named_records(flag_records)
    return {
        "total": total,
        "valid_total": len(valid_records),
        "error_total": error_total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "accuracy_excluding_errors": valid_correct / len(valid_records) if valid_records else 0.0,
        "answer_type_counts": dict(sorted(Counter(str(record.get("answer_type") or "unknown") for record in records).items())),
        "by_answer_type": by_answer_type,
        "multiple_choice_vs_open_ended": by_mode,
        "by_quality_flag": by_quality_flag,
        "per_pair": by_pair,
    }


def _summarize_buckets(records: list[dict[str, Any]], key_fn) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(key_fn(record), []).append(record)
    return {
        key: _bucket_metrics(items)
        for key, items in sorted(grouped.items())
    }


def _summarize_named_records(named_records: list[tuple[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for key, record in named_records:
        grouped.setdefault(key, []).append(record)
    return {
        key: _bucket_metrics(items)
        for key, items in sorted(grouped.items())
    }


def _bucket_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    valid = [record for record in records if not record.get("is_error")]
    correct = sum(int(bool(record.get("is_correct"))) for record in records)
    valid_correct = sum(int(bool(record.get("is_correct"))) for record in valid)
    return {
        "total": total,
        "valid_total": len(valid),
        "error_total": total - len(valid),
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "accuracy_excluding_errors": valid_correct / len(valid) if valid else 0.0,
    }


def _reference_answers(item: dict[str, Any]) -> list[str]:
    references = [_answer_to_text(item.get("answer"))]
    acceptable = item.get("acceptable_answers")
    if isinstance(acceptable, list):
        references.extend(_answer_to_text(value) for value in acceptable)
    elif acceptable is not None:
        references.append(_answer_to_text(acceptable))
    return [reference for reference in _merge_unique(references) if reference]


def _matches_any_reference(prediction: str, references: list[str], *, mode: str) -> bool:
    if not _clean_text(prediction):
        return False
    if mode == "text":
        return any(_text_answer_matches(prediction, reference) for reference in references)
    return any(_phrase_answer_matches(prediction, reference) for reference in references)


def _text_answer_matches(prediction: str, reference: str) -> bool:
    pred = _normalize_text_answer(prediction)
    ref = _normalize_text_answer(reference)
    if not pred or not ref:
        return False
    if pred == ref:
        return True
    quoted = [_normalize_text_answer(item) for item in re.findall(r"[\"'“”‘’](.*?)[\"'“”‘’]", prediction)]
    if ref in quoted:
        return True
    return ref in pred


def _phrase_answer_matches(prediction: str, reference: str) -> bool:
    pred = _normalize_phrase(prediction)
    ref = _normalize_phrase(reference)
    if not pred or not ref:
        return False
    if pred == ref:
        return True
    if _has_negated_reference(pred, ref):
        return False
    return ref in pred.split(" ; ") or f" {ref} " in f" {pred} " or f" {pred} " in f" {ref} "


def _has_negated_reference(pred_norm: str, ref_norm: str) -> bool:
    tokens = pred_norm.split()
    ref_tokens = ref_norm.split()
    if not tokens or not ref_tokens:
        return False
    for index in range(0, max(0, len(tokens) - len(ref_tokens) + 1)):
        if tokens[index : index + len(ref_tokens)] != ref_tokens:
            continue
        window = tokens[max(0, index - 3) : index]
        if any(token in NEGATION_WORDS for token in window):
            return True
    return False


def _choice_from_prediction(value: str | None, choices: list[str]) -> str | None:
    text = _clean_text(value)
    if not text or not choices:
        return None
    label_match = re.match(r"^\(?([A-Z])\)?[\.:\-\s]*", text.strip(), re.IGNORECASE)
    if label_match:
        index = ord(label_match.group(1).upper()) - ord("A")
        if 0 <= index < len(choices):
            remainder = text[label_match.end() :].strip()
            if not remainder or _phrase_answer_matches(remainder, choices[index]):
                return choices[index]
    for choice in choices:
        if _phrase_answer_matches(text, choice):
            return choice
    return text


def _extract_count_values(text: Any) -> set[int]:
    cleaned = _normalize_phrase(_answer_to_text(text))
    values: set[int] = set()
    for match in re.findall(r"-?\d+", cleaned):
        try:
            values.add(int(match))
        except ValueError:
            continue
    for token in cleaned.split():
        if token in NUMBER_WORDS:
            values.add(NUMBER_WORDS[token])
    return values


def _parse_binary(text: Any) -> bool | None:
    cleaned = _normalize_phrase(_answer_to_text(text))
    tokens = cleaned.split()
    if not tokens:
        return None
    if tokens[0] in YES_VALUES:
        return True
    if tokens[0] in NO_VALUES:
        return False
    if any(token in YES_VALUES for token in tokens):
        return True
    if any(token in NO_VALUES for token in tokens):
        return False
    return None


def _normalize_text_answer(value: Any) -> str:
    text = _strip_wrapping_quotes(_clean_text(value)).casefold()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_phrase(value: Any) -> str:
    text = _strip_wrapping_quotes(_clean_text(value)).casefold()
    text = "".join(" " if _is_punctuation(char) else char for char in text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = [token for token in text.split() if token not in ARTICLES]
    return " ".join(tokens)


def _strip_wrapping_quotes(value: str) -> str:
    text = _clean_text(value)
    quote_chars = "\"'“”‘’`"
    while len(text) >= 2 and text[0] in quote_chars and text[-1] in quote_chars:
        text = text[1:-1].strip()
    return text


def _is_punctuation(char: str) -> bool:
    return char in string.punctuation or unicodedata.category(char).startswith("P")


def _coerce_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [_clean_text(item) for item in value if _clean_text(item)]


def _answer_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", _answer_to_text(value)).strip()


def _merge_unique(values: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        cleaned = _clean_text(value)
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            merged.append(cleaned)
    return merged
