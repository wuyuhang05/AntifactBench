from __future__ import annotations

from typing import Any

from autoeval.experts.base import ExpertOutcome, VisualExpertSpec
from autoeval.experts.fallback_gpt_expert import GPTFallbackVisionExpert
from autoeval.stage1.schemas import CropSemanticQuery, coerce_crop_query, normalize_final_status
from prompts.stage2.local_verification import STAGE2_LOCAL_VERIFICATION_SYSTEM_PROMPT


class CropVLMExpert:
    expert_name = "crop_vlm"
    controller_kind = "crop_vlm"
    expert_aliases: tuple[str, ...] = ()

    def __init__(self, fallback_expert: GPTFallbackVisionExpert) -> None:
        self.fallback_expert = fallback_expert

    @classmethod
    def planner_card(cls) -> str:
        return (
            "Expert: `crop_vlm`\n"
            "Class: `CropVLMExpert`\n"
            "Role: inspect localized crops or masked regions and return local semantic evidence for one atomic primitive.\n"
            "Best for: local category, local abnormality type, coarse attribute, visibility cue, or coarse local semantic relation after localization.\n"
            "Inputs: crop images built from grounding boxes or segmenter masks plus a structured `crop_query`.\n"
            "Output: one local evidence verdict plus the selected answer choice and a brief evidence summary.\n"
            "Do not use for: exact count, exact geometry, exact text/OCR, global relation, proposing boxes, or segmentation."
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

    def verify(
        self,
        *,
        image_paths: list[str] | None = None,
        crop_artifacts: list[dict[str, Any]] | None = None,
        target_summary: str,
        target_type: str,
        stage1_status: str,
        evidence_role: str,
        contrastive_alternatives: list[str] | None = None,
        crop_query: CropSemanticQuery | dict[str, Any] | None = None,
        evidence_hints: list[str] | None = None,
    ) -> ExpertOutcome:
        evidence_hints = evidence_hints or []
        contrastive_alternatives = [str(item).strip() for item in (contrastive_alternatives or []) if str(item).strip()][:2]
        normalized_crop_query = crop_query if isinstance(crop_query, CropSemanticQuery) else coerce_crop_query(crop_query)
        if normalized_crop_query is None:
            raise RuntimeError("crop_vlm.verify requires a structured atomic crop_query.")
        normalized_artifacts = self._normalize_crop_artifacts(
            crop_artifacts=crop_artifacts or [],
            image_paths=image_paths or [],
        )
        resolved_image_paths = [str(item["crop_path"]) for item in normalized_artifacts if str(item.get("crop_path", "")).strip()]
        if not resolved_image_paths:
            raise RuntimeError("crop_vlm.verify requires at least one localized crop image.")
        image_inventory = self._format_image_inventory(normalized_artifacts)
        choice_block = "\n".join(f"- {choice}" for choice in normalized_crop_query.choices)
        contrast_block = "\n".join(f"- {item}" for item in contrastive_alternatives) if contrastive_alternatives else "- none supplied"
        user_text = (
            "Local evidence task:\n"
            f"- primitive_type: {normalized_crop_query.primitive_type}\n"
            f"- question: {normalized_crop_query.question}\n"
            f"- supporting_only: {normalized_crop_query.supporting_only}\n"
            f"- evidence_role: {evidence_role}\n"
            "Answer choices:\n"
            f"{choice_block}\n\n"
            "Target context (for context only, not as a multi-part question):\n"
            f"- target_summary: {target_summary}\n"
            f"- target_type: {target_type}\n"
            f"- stage1_status: {stage1_status}\n"
            f"- evidence_hints: {evidence_hints}\n\n"
            "Main contrastive alternatives to distinguish from the target:\n"
            f"{contrast_block}\n\n"
            f"{image_inventory}\n"
            "The provided localized images may be masked crops where non-selected pixels are blacked out.\n"
            "Images sharing the same `region_id` are paired views of the same candidate target region, not different objects.\n"
            "Use `anchor_context` views to preserve host/support/contact context around the target region.\n"
            "Judge only from the provided images and their inventory descriptions.\n"
            "Return the best answer choice for this one atomic primitive.\n"
            "Prefer the target interpretation only if it is better supported than the listed alternatives.\n"
            "If a listed alternative is better supported, choose that option and mark the status as `contradicted`.\n"
            "Do not answer count, geometry, exact text, or global relation."
        )
        payload, backend = self.fallback_expert.run_json(
            expert_name=self.expert_name,
            system_prompt=STAGE2_LOCAL_VERIFICATION_SYSTEM_PROMPT,
            user_text=user_text,
            image_paths=resolved_image_paths,
            max_output_tokens=self.fallback_expert.client.config.max_output_tokens,
        )
        if not isinstance(payload, dict):
            payload = {}
        verdict = normalize_final_status(payload.get("status"))
        confidence = payload.get("confidence", 0.5)
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = 0.5
        return ExpertOutcome(
            status="ok",
            verdict=verdict,
            confidence=confidence,
            summary=str(payload.get("evidence_summary") or payload.get("rationale") or payload.get("answer") or ""),
            raw_output={
                **payload,
                "primitive_type": str(payload.get("primitive_type") or normalized_crop_query.primitive_type),
                "selected_option": str(payload.get("selected_option") or ""),
            },
            backend=backend,
        )

    def _normalize_crop_artifacts(
        self,
        *,
        crop_artifacts: list[dict[str, Any]],
        image_paths: list[str],
    ) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        if crop_artifacts:
            for index, artifact in enumerate(crop_artifacts, start=1):
                if not isinstance(artifact, dict):
                    continue
                crop_path = str(artifact.get("crop_path", "")).strip()
                if not crop_path:
                    continue
                item = dict(artifact)
                item["crop_path"] = crop_path
                item["image_index"] = index
                normalized.append(item)
            return normalized
        for index, image_path in enumerate(image_paths, start=1):
            normalized.append(
                {
                    "crop_path": str(image_path),
                    "view_type": "unspecified",
                    "region_id": f"img_{index}",
                    "image_index": index,
                    "anchor_region_ids": [],
                }
            )
        return normalized

    def _format_image_inventory(self, crop_artifacts: list[dict[str, Any]]) -> str:
        if not crop_artifacts:
            return "Localized image inventory:\n- No crop metadata provided."
        lines = ["Localized image inventory:"]
        view_groups: dict[str, list[str]] = {}
        for artifact in crop_artifacts:
            region_id = str(artifact.get("region_id", "")).strip() or "unknown_region"
            view_type = str(artifact.get("view_type", "unspecified")).strip() or "unspecified"
            view_groups.setdefault(region_id, []).append(view_type)
        paired_regions = sorted(region_id for region_id, views in view_groups.items() if len(set(views)) > 1)
        if paired_regions:
            lines.append(
                "- Paired view note: images with the same `region_id` are alternate views of the same candidate region."
            )
            lines.append(f"- Region ids with multiple views: {paired_regions}")
        for artifact in crop_artifacts:
            image_index = int(artifact.get("image_index", 0) or 0)
            region_id = str(artifact.get("region_id", "")).strip() or "unknown_region"
            label = str(artifact.get("label", "")).strip()
            role = str(artifact.get("role", "")).strip()
            view_type = str(artifact.get("view_type", "unspecified")).strip() or "unspecified"
            crop_mode = str(artifact.get("crop_mode", "")).strip() or "unknown"
            source_expert = str(artifact.get("source_expert", "")).strip() or "unknown"
            anchor_region_ids = [str(item).strip() for item in artifact.get("anchor_region_ids", []) if str(item).strip()]
            anchor_labels = [str(item).strip() for item in artifact.get("anchor_labels", []) if str(item).strip()]
            target_desc = f"region_id={region_id}"
            if label:
                target_desc += f", label={label}"
            if role:
                target_desc += f", role={role}"
            if view_type == "tight":
                purpose = "tight target-focused crop around one localized candidate region"
            elif view_type == "anchor_context":
                purpose = "wider context crop that keeps the target together with its anchor/support context"
            else:
                purpose = "localized crop for target inspection"
            anchor_desc = "none"
            if anchor_region_ids or anchor_labels:
                anchor_parts: list[str] = []
                if anchor_region_ids:
                    anchor_parts.append(f"region_ids={anchor_region_ids}")
                if anchor_labels:
                    anchor_parts.append(f"labels={anchor_labels}")
                anchor_desc = ", ".join(anchor_parts)
            lines.append(
                f"- Image {image_index}: {target_desc}; view_type={view_type}; purpose={purpose}; "
                f"crop_mode={crop_mode}; anchors={anchor_desc}; source_expert={source_expert}"
            )
        return "\n".join(lines)
