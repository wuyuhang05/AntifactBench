from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autoeval.data.benchmark_loader import BenchmarkRow
from autoeval.data.scene_graph_loader import (
    SceneGraph,
    scene_graph_counterfactual_focus_block,
    scene_graph_prompt_block,
)
from autoeval.vqa.no_choice_vqa import (
    JSONLLMClient,
    _as_list,
    _clean_text,
    _fallback_counterfactual_point,
    _merge_unique,
    _normalize_graph_refs,
    _normalize_obligation_type,
    _normalize_priority,
    _normalize_quality_flags,
)
from prompts.vqa.counterfactual_detection_eval import COUNTERFACTUAL_DETECTION_EVAL_SYSTEM_PROMPT
from prompts.vqa.counterfactual_detection_generation import COUNTERFACTUAL_DETECTION_GENERATION_SYSTEM_PROMPT


DETECTION_LABELS = ("SATISFIED", "NOT_SATISFIED", "PARTIAL", "UNCERTAIN")
CLAIM_POLARITIES = ("positive", "negative")
EXPECTED_LABEL_BY_POLARITY = {
    "positive": "SATISFIED",
    "negative": "NOT_SATISFIED",
}


@dataclass
class DetectionPair:
    pair_id: str
    anchor: str
    obligation_type: str
    positive_claim: str
    negative_claim: str
    graph_refs: list[str]
    rationale: str
    quality_flags: list[str]


class CounterfactualDetectionClaimGenerator:
    """Generate balanced positive/negative verification claims from scene graphs."""

    def __init__(
        self,
        client: JSONLLMClient,
        *,
        max_pairs_per_row: int = 2,
        max_output_tokens: int = 6000,
    ) -> None:
        self.client = client
        self.max_pairs_per_row = max(0, min(int(max_pairs_per_row), 2))
        self.max_output_tokens = int(max_output_tokens)

    def generate_for_row(self, *, row: BenchmarkRow, scene_graph: SceneGraph) -> list[dict[str, Any]]:
        self._ensure_client_available()
        if self.max_pairs_per_row <= 0:
            return []
        payload = self.client.generate_json(
            system_prompt=COUNTERFACTUAL_DETECTION_GENERATION_SYSTEM_PROMPT,
            user_text=self._build_generation_user_text(row=row, scene_graph=scene_graph),
            image_paths=[],
            max_output_tokens=self.max_output_tokens,
        )
        pairs = self._coerce_pairs(payload, row=row, scene_graph=scene_graph)
        selected = self._select_pairs(pairs)
        claim_items: list[dict[str, Any]] = []
        for index, pair in enumerate(selected, start=1):
            pair_id = f"{row.testcase_id}__{row.row_id}__c{index:02d}"
            claim_items.extend(_claim_items_from_pair(pair=pair, row=row, pair_id=pair_id))
        return claim_items

    def _ensure_client_available(self) -> None:
        available = getattr(self.client, "available", None)
        if callable(available) and not bool(available()):
            raise RuntimeError("Counterfactual detection claim generation requires an available text LLM client.")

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
            f"Claim pair budget: {self.max_pairs_per_row}\n\n"
            "Binding metadata for output only. Do not use image_path/img_path/model/score to derive claims:\n"
            f"{json.dumps(binding_metadata, ensure_ascii=True, sort_keys=True)}\n\n"
            "Caption:\n"
            f"{row.caption or scene_graph.caption}\n\n"
            "Scene graph:\n"
            f"{scene_graph_prompt_block(scene_graph)}\n\n"
            f"{scene_graph_counterfactual_focus_block(scene_graph)}\n\n"
            "Reasoning trace JSON:\n"
            f"{json.dumps(reasoning_trace, ensure_ascii=True, sort_keys=True)}\n"
        )

    def _coerce_pairs(
        self,
        payload: dict[str, Any] | list[Any] | None,
        *,
        row: BenchmarkRow,
        scene_graph: SceneGraph,
    ) -> list[DetectionPair]:
        del row
        raw_pairs: Any = []
        if isinstance(payload, dict):
            for key in ("pairs", "claim_pairs", "items"):
                if isinstance(payload.get(key), list):
                    raw_pairs = payload[key]
                    break
            if not raw_pairs and _looks_like_pair(payload):
                raw_pairs = [payload]
        elif isinstance(payload, list):
            raw_pairs = payload

        pairs: list[DetectionPair] = []
        for index, raw_pair in enumerate(raw_pairs if isinstance(raw_pairs, list) else [], start=1):
            pair = self._coerce_pair(raw_pair, scene_graph=scene_graph, index=index)
            if pair is not None:
                pairs.append(pair)
        return pairs

    def _coerce_pair(self, raw_pair: Any, *, scene_graph: SceneGraph, index: int) -> DetectionPair | None:
        if not isinstance(raw_pair, dict):
            return None
        positive_claim = _clean_claim(raw_pair.get("positive_claim") or raw_pair.get("positive"))
        negative_claim = _clean_claim(raw_pair.get("negative_claim") or raw_pair.get("negative"))
        if not positive_claim or not negative_claim:
            return None
        if _is_broad_global_claim(positive_claim) or _is_broad_global_claim(negative_claim):
            return None
        anchor = _clean_text(raw_pair.get("anchor") or raw_pair.get("shared_anchor") or "")
        if not anchor:
            anchor = _infer_anchor_from_claims(positive_claim=positive_claim, negative_claim=negative_claim)
        if not anchor:
            return None
        graph_refs, graph_ref_flags = _normalize_graph_refs(raw_pair.get("graph_refs"), scene_graph)
        obligation_type = _normalize_obligation_type(raw_pair.get("obligation_type"), answer_type="attribute")
        quality_flags = _normalize_quality_flags(raw_pair.get("quality_flags"))
        priority = _normalize_priority(raw_pair.get("priority"))
        if priority:
            quality_flags = _merge_unique(quality_flags, [priority])
        quality_flags = _merge_unique(quality_flags, graph_ref_flags)
        rationale = _clean_text(raw_pair.get("rationale") or raw_pair.get("reason") or _fallback_counterfactual_point(scene_graph))
        pair_id = _clean_text(raw_pair.get("pair_id") or raw_pair.get("claim_pair_id") or f"c{index}")
        return DetectionPair(
            pair_id=pair_id,
            anchor=anchor,
            obligation_type=obligation_type,
            positive_claim=positive_claim,
            negative_claim=negative_claim,
            graph_refs=graph_refs,
            rationale=rationale,
            quality_flags=quality_flags,
        )

    def _select_pairs(self, pairs: list[DetectionPair]) -> list[DetectionPair]:
        deduped: list[DetectionPair] = []
        seen: set[tuple[str, str]] = set()
        for pair in pairs:
            key = (_normalize_claim_for_match(pair.positive_claim), _normalize_claim_for_match(pair.negative_claim))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(pair)
        return sorted(deduped, key=_pair_sort_key)[: self.max_pairs_per_row]


def load_detection_claims_jsonl(path: str | Path, *, max_items: int | None = None) -> list[dict[str, Any]]:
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


def build_detection_eval_user_text(item: dict[str, Any]) -> str:
    return f"Claim: {_clean_text(item.get('claim'))}"


class CounterfactualDetectionEvaluator:
    def __init__(self, client: JSONLLMClient, *, max_output_tokens: int = 800) -> None:
        self.client = client
        self.max_output_tokens = int(max_output_tokens)

    def evaluate_item(self, item: dict[str, Any]) -> dict[str, Any]:
        self._ensure_client_available()
        image_path = str(item.get("image_path", "")).strip()
        if not image_path:
            raise RuntimeError(f"Detection claim {item.get('claim_id')} is missing image_path.")
        payload = self.client.generate_json(
            system_prompt=COUNTERFACTUAL_DETECTION_EVAL_SYSTEM_PROMPT,
            user_text=build_detection_eval_user_text(item),
            image_paths=[image_path],
            max_output_tokens=self.max_output_tokens,
        )
        prediction = normalize_detection_prediction(payload)
        is_correct, match_reason = score_detection_prediction(item=item, prediction=prediction)
        return build_detection_eval_record(
            item=item,
            prediction=prediction,
            is_correct=is_correct,
            match_reason=match_reason,
            is_error=False,
        )

    def _ensure_client_available(self) -> None:
        available = getattr(self.client, "available", None)
        if callable(available) and not bool(available()):
            raise RuntimeError("Counterfactual detection eval requires an available vision LLM client.")


def normalize_detection_prediction(payload: Any) -> dict[str, Any]:
    if isinstance(payload, list) and payload and isinstance(payload[0], dict):
        payload = payload[0]
    if not isinstance(payload, dict):
        raise RuntimeError("Counterfactual detection evaluator did not return a JSON object.")
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))
    return {
        "label": _normalize_detection_label(payload.get("label") or payload.get("answer")),
        "confidence": round(confidence, 4),
        "rationale": _clean_text(payload.get("rationale") or payload.get("reason")),
        "raw_response": payload,
    }


def score_detection_prediction(*, item: dict[str, Any], prediction: dict[str, Any]) -> tuple[bool, str]:
    expected_label = _normalize_detection_label(item.get("expected_label"))
    predicted_label = _normalize_detection_label(prediction.get("label"))
    if not expected_label:
        polarity = str(item.get("claim_polarity") or "").strip().lower()
        expected_label = EXPECTED_LABEL_BY_POLARITY.get(polarity, "")
    if not predicted_label:
        return False, "missing_label"
    if predicted_label in {"PARTIAL", "UNCERTAIN"}:
        return False, predicted_label.lower()
    if predicted_label == expected_label:
        return True, "label_matches_expected"
    return False, "label_mismatch"


def build_detection_eval_record(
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
        "claim_pair_id": item.get("claim_pair_id"),
        "claim_id": item.get("claim_id"),
        "claim": item.get("claim"),
        "claim_polarity": item.get("claim_polarity"),
        "expected_label": item.get("expected_label"),
        "anchor": item.get("anchor"),
        "obligation_type": item.get("obligation_type"),
        "graph_refs": item.get("graph_refs", []),
        "quality_flags": item.get("quality_flags", []),
        "prediction_label": prediction.get("label"),
        "confidence": prediction.get("confidence"),
        "prediction_rationale": prediction.get("rationale"),
        "raw_response": prediction.get("raw_response"),
        "is_correct": bool(is_correct) and not bool(is_error),
        "score": 1 if bool(is_correct) and not bool(is_error) else 0,
        "match_reason": match_reason,
        "is_error": bool(is_error),
        "error": error,
    }


def build_detection_error_record(item: dict[str, Any], exc: BaseException) -> dict[str, Any]:
    return build_detection_eval_record(
        item=item,
        prediction=None,
        is_correct=False,
        match_reason="error",
        is_error=True,
        error=f"{type(exc).__name__}: {exc}",
    )


def summarize_detection_eval_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    valid_records = [record for record in records if not record.get("is_error")]
    error_total = total - len(valid_records)
    correct = sum(int(bool(record.get("is_correct"))) for record in records)
    positives = [record for record in valid_records if record.get("claim_polarity") == "positive"]
    negatives = [record for record in valid_records if record.get("claim_polarity") == "negative"]
    positive_correct = sum(
        int(record.get("prediction_label") == "SATISFIED" and bool(record.get("is_correct")))
        for record in positives
    )
    negative_correct = sum(
        int(record.get("prediction_label") == "NOT_SATISFIED" and bool(record.get("is_correct")))
        for record in negatives
    )
    positive_recall = positive_correct / len(positives) if positives else 0.0
    negative_specificity = negative_correct / len(negatives) if negatives else 0.0
    label_counts = Counter(str(record.get("prediction_label") or "UNKNOWN") for record in valid_records)
    yes_rate = label_counts.get("SATISFIED", 0) / len(valid_records) if valid_records else 0.0
    partial_rate = label_counts.get("PARTIAL", 0) / len(valid_records) if valid_records else 0.0
    uncertain_rate = label_counts.get("UNCERTAIN", 0) / len(valid_records) if valid_records else 0.0
    return {
        "total": total,
        "valid_total": len(valid_records),
        "error_total": error_total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "accuracy_excluding_errors": correct / len(valid_records) if valid_records else 0.0,
        "positive_total": len(positives),
        "negative_total": len(negatives),
        "positive_recall": positive_recall,
        "negative_specificity": negative_specificity,
        "balanced_accuracy": (positive_recall + negative_specificity) / 2 if positives and negatives else 0.0,
        "yes_rate": yes_rate,
        "partial_rate": partial_rate,
        "uncertain_rate": uncertain_rate,
        "prediction_label_counts": dict(sorted(label_counts.items())),
        "obligation_type_counts": dict(sorted(Counter(str(record.get("obligation_type") or "unknown") for record in records).items())),
        "by_obligation_type": _summarize_buckets(records, lambda record: str(record.get("obligation_type") or "unknown")),
        "by_claim_polarity": _summarize_buckets(records, lambda record: str(record.get("claim_polarity") or "unknown")),
    }


def _claim_items_from_pair(*, pair: DetectionPair, row: BenchmarkRow, pair_id: str) -> list[dict[str, Any]]:
    base = {
        "source_row_id": row.row_id,
        "testcase_id": row.testcase_id,
        "image_path": row.image_path,
        "claim_pair_id": pair_id,
        "source_pair_id": f"{row.testcase_id}__gt" if _is_gt_image_row(row) else None,
        "anchor": pair.anchor,
        "obligation_type": pair.obligation_type,
        "graph_refs": pair.graph_refs,
        "rationale": pair.rationale,
        "quality_flags": pair.quality_flags,
    }
    return [
        {
            **base,
            "claim_id": f"{pair_id}__pos",
            "claim_polarity": "positive",
            "claim": pair.positive_claim,
            "expected_label": "SATISFIED",
        },
        {
            **base,
            "claim_id": f"{pair_id}__neg",
            "claim_polarity": "negative",
            "claim": pair.negative_claim,
            "expected_label": "NOT_SATISFIED",
        },
    ]


def _summarize_buckets(records: list[dict[str, Any]], key_fn) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(key_fn(record), []).append(record)
    return {key: _bucket_metrics(items) for key, items in sorted(grouped.items())}


def _bucket_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    valid = [record for record in records if not record.get("is_error")]
    correct = sum(int(bool(record.get("is_correct"))) for record in records)
    valid_correct = sum(int(bool(record.get("is_correct"))) for record in valid)
    label_counts = Counter(str(record.get("prediction_label") or "UNKNOWN") for record in valid)
    return {
        "total": total,
        "valid_total": len(valid),
        "error_total": total - len(valid),
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "accuracy_excluding_errors": valid_correct / len(valid) if valid else 0.0,
        "yes_rate": label_counts.get("SATISFIED", 0) / len(valid) if valid else 0.0,
        "partial_total": label_counts.get("PARTIAL", 0),
        "uncertain_total": label_counts.get("UNCERTAIN", 0),
    }


def _normalize_detection_label(value: Any) -> str:
    text = str(value or "").strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "YES": "SATISFIED",
        "TRUE": "SATISFIED",
        "SUPPORTED": "SATISFIED",
        "MATCH": "SATISFIED",
        "NO": "NOT_SATISFIED",
        "FALSE": "NOT_SATISFIED",
        "UNSUPPORTED": "NOT_SATISFIED",
        "NOT_SUPPORTED": "NOT_SATISFIED",
        "MISMATCH": "NOT_SATISFIED",
        "UNKNOWN": "UNCERTAIN",
        "UNSURE": "UNCERTAIN",
    }
    text = aliases.get(text, text)
    return text if text in DETECTION_LABELS else ""


def _clean_claim(value: Any) -> str:
    claim = _clean_text(value)
    if not claim:
        return ""
    if claim[-1] not in ".!?":
        claim = f"{claim}."
    return claim


def _looks_like_pair(payload: dict[str, Any]) -> bool:
    return bool(payload.get("positive_claim") or payload.get("negative_claim"))


def _is_broad_global_claim(claim: str) -> bool:
    text = claim.lower()
    return any(
        pattern in text
        for pattern in (
            "counterfactual point",
            "counterfactual element",
            "something unusual",
            "the image is unusual",
            "the image contains a counterfactual",
        )
    )


def _infer_anchor_from_claims(*, positive_claim: str, negative_claim: str) -> str:
    positive_tokens = _content_tokens(positive_claim)
    negative_tokens = _content_tokens(negative_claim)
    common = [token for token in positive_tokens if token in negative_tokens]
    return " ".join(common[:5])


def _content_tokens(value: str) -> list[str]:
    text = re.sub(r"[^a-z0-9]+", " ", value.lower())
    stopwords = {
        "a",
        "an",
        "the",
        "is",
        "are",
        "of",
        "by",
        "with",
        "and",
        "or",
        "in",
        "on",
        "to",
        "be",
        "made",
        "formed",
        "visible",
    }
    return [token for token in text.split() if token and token not in stopwords]


def _normalize_claim_for_match(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _pair_sort_key(pair: DetectionPair) -> tuple[int, int, str]:
    priority = min((0 if flag == "counterfactual_focal" else 1 for flag in pair.quality_flags), default=1)
    return (priority, len(pair.positive_claim) + len(pair.negative_claim), pair.anchor)


def _is_gt_image_row(row: BenchmarkRow) -> bool:
    img_path = str(row.img_path or row.image_path)
    return "_gt." in img_path or img_path.endswith("_gt.png")
