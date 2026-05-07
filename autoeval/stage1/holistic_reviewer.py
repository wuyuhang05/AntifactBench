from __future__ import annotations

import re

from autoeval.data.scene_graph_loader import (
    SceneGraph,
    scene_graph_counterfactual_focus_block,
    scene_graph_prompt_block,
)
from autoeval.llm.gpt_client import RepoGPTClient
from autoeval.stage1.schemas import HolisticReview, clamp_score, normalize_alignment_label
from prompts.stage1.holistic_review import STAGE1_HOLISTIC_REVIEW_SYSTEM_PROMPT


class HolisticReviewer:
    def __init__(self, client: RepoGPTClient) -> None:
        self.client = client

    def review(self, *, scene_graph: SceneGraph, image_path: str) -> HolisticReview:
        if not self.client.available():
            raise RuntimeError("Stage 1 holistic review requires configured model credentials.")

        user_text = (
            "Review this benchmark case.\n\n"
            f"{scene_graph_prompt_block(scene_graph)}\n\n"
            f"{scene_graph_counterfactual_focus_block(scene_graph)}\n\n"
            "Instructions:\n"
            "- Judge broad prompt-image alignment first.\n"
            "- Only use `major_mismatches` for prompt-central obligations whose dominant reading looks wrong/opposite.\n"
            "- Keep major mismatches and suspicious notes anchored to prompt-explicit content.\n"
            "- Do not invent extra requirements by unpacking a simple activity or object into extra relations or style details that the prompt never asked for.\n"
            "- Do not over-penalize unresolved local details.\n"
            "- Do not use missing boundary cues, transfer completion, exact threshold proof, or visibility gaps as a `major_mismatch` unless they clearly imply the opposite reading.\n"
            "- If one unresolved issue is a decisive exact clause, keep the broad verdict at partial rather than pass.\n"
            "- Do not mark fail only because a decisive local clause is occluded or uncertain when broad composition still matches.\n"
            "- Call out suspicious and uncertain regions for later targeted follow-up.\n"
            "- Treat suspicious areas as diagnostic hints by default, not automatic strict failures.\n"
            "- Keep prompt-external seam, realism, decorative color, or hand-crafted sub-relation concerns out of major mismatches unless the prompt explicitly makes them decisive.\n"
            "- OOD / ANTIFACT content is expected when the caption asks for it.\n"
        )
        payload = self.client.generate_json(
            system_prompt=STAGE1_HOLISTIC_REVIEW_SYSTEM_PROMPT,
            user_text=user_text,
            image_paths=[image_path],
            max_output_tokens=self.client.config.max_output_tokens,
        ) or {}
        return self._coerce_review(payload, fallback_used=False)

    def _coerce_review(self, payload: dict, *, fallback_used: bool) -> HolisticReview:
        payload = self._sanitize_review_payload(payload)
        return HolisticReview(
            overall_alignment_label=normalize_alignment_label(payload.get("overall_alignment_label")),
            overall_alignment_score=clamp_score(payload.get("overall_alignment_score"), default=0.5),
            overall_rationale=str(payload.get("overall_rationale", "")).strip(),
            major_matches=[str(item) for item in payload.get("major_matches", [])][:6],
            major_mismatches=[str(item) for item in payload.get("major_mismatches", [])][:6],
            suspicious_areas=[str(item) for item in payload.get("suspicious_areas", [])][:8],
            uncertain_areas=[str(item) for item in payload.get("uncertain_areas", [])][:8],
            backend=self.client.metadata(fallback_used=fallback_used, backend_type="stage1_holistic_review"),
            raw_response=payload,
        )

    def _sanitize_review_payload(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            return {}
        major_mismatches = [str(item).strip() for item in payload.get("major_mismatches", []) if str(item).strip()]
        if not major_mismatches:
            return payload

        kept_major: list[str] = []
        moved_suspicious = [str(item).strip() for item in payload.get("suspicious_areas", []) if str(item).strip()]
        moved_uncertain = [str(item).strip() for item in payload.get("uncertain_areas", []) if str(item).strip()]
        sanitized_count = 0

        for item in major_mismatches:
            if not self._is_uncertainty_only_major_mismatch(item):
                kept_major.append(item)
                continue
            sanitized_count += 1
            destination = moved_uncertain if self._looks_uncertain_note(item) else moved_suspicious
            if item not in destination:
                destination.append(item)

        if sanitized_count == 0:
            return payload

        sanitized = dict(payload)
        sanitized["major_mismatches"] = kept_major[:6]
        sanitized["suspicious_areas"] = moved_suspicious[:8]
        sanitized["uncertain_areas"] = moved_uncertain[:8]

        if not kept_major:
            label = normalize_alignment_label(sanitized.get("overall_alignment_label"))
            score = clamp_score(sanitized.get("overall_alignment_score"), default=0.5)
            if label == "fail":
                sanitized["overall_alignment_label"] = "partial"
                sanitized["overall_alignment_score"] = max(score, 0.58)
            elif label == "uncertain":
                sanitized["overall_alignment_label"] = "partial"
                sanitized["overall_alignment_score"] = max(score, 0.62)
            elif label == "partial":
                sanitized["overall_alignment_score"] = max(score, 0.7)

        rationale = str(sanitized.get("overall_rationale", "")).strip()
        note = "Uncertainty-only or threshold-style major mismatches were downgraded to diagnostic notes."
        if note not in rationale:
            sanitized["overall_rationale"] = f"{rationale} {note}".strip()
        return sanitized

    def _is_uncertainty_only_major_mismatch(self, text: str) -> bool:
        lowered = str(text or "").strip().lower()
        if not lowered:
            return False
        if self._looks_opposite_reading(lowered):
            return False
        uncertainty_patterns = (
            "unclear",
            "uncertain",
            "hard to verify",
            "cannot verify",
            "can't verify",
            "not fully verifiable",
            "not clearly visible",
            "not clearly seen",
            "not visible",
            "off-frame",
            "cropped out",
            "occluded",
            "boundary cue",
            "boundary cues",
            "occlusion rim",
            "occlusion rims",
            "indentation",
            "wrapping edge",
            "wrapping edges",
            "tissue overlap",
            "clean outline",
            "exact threshold",
            "threshold is not settled",
            "threshold not settled",
            "body-scale proof",
            "perspective-corrected",
            "transfer completion",
            "clear transfer",
            "clear contact",
            "firm contact",
            "micro-contact",
            "fully inside",
            "inside the opening",
            "textbook",
            "full-image coverage",
            "scene-wide proof",
            "global proof",
            "exhaustive proof",
            "realism",
            "ontology",
        )
        return any(pattern in lowered for pattern in uncertainty_patterns)

    def _looks_uncertain_note(self, text: str) -> bool:
        lowered = str(text or "").strip().lower()
        return any(
            marker in lowered
            for marker in (
                "unclear",
                "uncertain",
                "hard to verify",
                "cannot verify",
                "cannot be fully verified",
                "can't verify",
                "not fully verifiable",
                "not clearly visible",
                "not visible",
                "off-frame",
                "cropped out",
                "occluded",
            )
        )

    def _looks_opposite_reading(self, text: str) -> bool:
        normalized = re.sub(r"\s+", " ", str(text or "").strip().lower())
        lowered = f" {normalized} "
        opposite_patterns = (
            " opposite ",
            " instead of ",
            " rather than ",
            " looks like ",
            " reads as ",
            " shows a normal ",
            " shows the normal ",
            " clearly not ",
            " absent ",
            " missing ",
            " wrong count ",
            " extra ",
            " fewer ",
            " more than ",
            " less than ",
            " below rather than above ",
            " above rather than below ",
            " left rather than right ",
            " right rather than left ",
        )
        return any(pattern in lowered for pattern in opposite_patterns)
