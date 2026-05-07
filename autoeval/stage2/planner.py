from __future__ import annotations

from typing import Any

from autoeval.data.scene_graph_loader import (
    SceneGraph,
    scene_graph_counterfactual_focus_block,
    scene_graph_focus_block,
)
from autoeval.experts.registry import VisualExpertRegistry, VisualExpertRuntimeConfig
from autoeval.llm.gpt_client import RepoGPTClient
from autoeval.stage1.schemas import (
    HolisticReview,
    PlannerDecision,
    VerificationTarget,
    clamp_score,
    normalize_sam_mode,
    normalize_action_intent,
    normalize_action_type,
    normalize_final_status,
)
from prompts.stage2.planner import (
    DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT,
    build_stage2_target_planner_system_prompt,
    normalize_stage2_planner_prompt_variant,
)


class TargetPlanner:
    def __init__(
        self,
        client: RepoGPTClient,
        *,
        expert_registry: VisualExpertRegistry,
        runtime_config: VisualExpertRuntimeConfig | None = None,
        prompt_variant: str = DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT,
    ) -> None:
        self.client = client
        self.expert_registry = expert_registry
        self.runtime_config = runtime_config or VisualExpertRuntimeConfig()
        self.prompt_variant = normalize_stage2_planner_prompt_variant(prompt_variant)
        self.system_prompt = build_stage2_target_planner_system_prompt(
            expert_cards=self.expert_registry.planner_cards_text(),
            allowed_expert_names=self.expert_registry.planner_names(),
            prompt_variant=self.prompt_variant,
        )

    def plan(
        self,
        *,
        scene_graph: SceneGraph,
        image_path: str,
        stage1_review: HolisticReview,
        target: VerificationTarget,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
        tool_history: list[dict[str, Any]],
        remaining_budgets: dict[str, int],
        budget_exhausted: bool,
    ) -> PlannerDecision:
        if not self.client.available():
            raise RuntimeError(
                f"Stage 2 target planning requires {self.client.config.model_version} credentials."
            )

        payload = self.client.generate_json(
            system_prompt=self.system_prompt,
            user_text=self._build_user_text(
                scene_graph=scene_graph,
                stage1_review=stage1_review,
                target=target,
                region_memory=region_memory,
                participant_memory=participant_memory,
                tool_history=tool_history,
                remaining_budgets=remaining_budgets,
                budget_exhausted=budget_exhausted,
            ),
            image_paths=[image_path],
            max_output_tokens=self.client.config.max_output_tokens,
        ) or {}
        return self._coerce_decision(
            payload,
            target=target,
            region_memory=region_memory,
            participant_memory=participant_memory,
        )

    def _build_user_text(
        self,
        *,
        scene_graph: SceneGraph,
        stage1_review: HolisticReview,
        target: VerificationTarget,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
        tool_history: list[dict[str, Any]],
        remaining_budgets: dict[str, int],
        budget_exhausted: bool,
    ) -> str:
        focus_block = scene_graph_focus_block(scene_graph, target.graph_refs)
        counterfactual_focus = scene_graph_counterfactual_focus_block(scene_graph)
        history = self._compact_tool_history_for_prompt(tool_history)
        compact_region_memory = self._compact_region_memory_for_prompt(region_memory)
        need_localized_evidence = self._needs_localized_evidence(
            target=target,
            region_memory=region_memory,
            participant_memory=participant_memory,
        )
        spatial_evidence_acquired = any(
            str(item.get("kind")) == "observation"
            and str(item.get("expert_name")) in {
                self.expert_registry.get_name_by_kind("geometry"),
                self.expert_registry.get_name_by_kind("depth"),
            }
            and str(item.get("status")) == "ok"
            for item in tool_history
            if isinstance(item, dict)
        )
        localized_region_count = sum(
            1
            for region in region_memory
            if isinstance(region, dict) and (bool(region.get("mask_path")) or self._bbox_like(region.get("bbox")))
        )
        quantity_target = target.expected_count is not None
        return (
            "Original prompt contract:\n"
            f"- caption: {scene_graph.caption}\n\n"
            f"{counterfactual_focus}\n\n"
            "Benchmark target:\n"
            f"- target_id: {target.target_id}\n"
            f"- summary: {target.summary}\n"
            f"- target_type: {target.target_type}\n"
            f"- polarity: {target.polarity}\n"
            f"- priority: {target.priority}\n"
            f"- focality: {target.focality}\n"
            f"- evidence_role: {target.evidence_role}\n"
            f"- verification_scope: {target.verification_scope}\n"
            f"- verification_mode: {target.verification_mode}\n"
            f"- context_anchor: {target.context_anchor}\n"
            f"- exactness_level: {target.exactness_level}\n"
            f"- strict_needed: {target.strict_needed}\n"
            f"- stage1_status: {target.stage1_status}\n"
            f"- mandatory_reasons: {target.mandatory_reasons}\n"
            f"- coverage_unit_ids: {target.coverage_unit_ids}\n"
            f"- graph_refs: {target.graph_refs}\n"
            f"- anchor_refs: {target.anchor_refs}\n"
            f"- expected_count: {target.expected_count}\n"
            f"- expected_text: {target.expected_text}\n"
            f"- contrastive_alternatives: {target.contrastive_alternatives}\n"
            f"- selected_for_stage2: {target.selected_for_stage2}\n"
            f"- rationale: {target.rationale}\n\n"
            "Stage 1 context:\n"
            f"- overall_alignment_label: {stage1_review.overall_alignment_label}\n"
            f"- overall_alignment_score: {stage1_review.overall_alignment_score}\n"
            f"- overall_rationale: {stage1_review.overall_rationale}\n"
            f"- major_matches: {stage1_review.major_matches}\n"
            f"- major_mismatches: {stage1_review.major_mismatches}\n"
            f"- suspicious_areas: {stage1_review.suspicious_areas}\n"
            f"- uncertain_areas: {stage1_review.uncertain_areas}\n\n"
            "Focused scene graph context:\n"
            f"{focus_block}\n\n"
            "Current region memory:\n"
            f"{compact_region_memory}\n\n"
            "Participant memory:\n"
            f"{participant_memory}\n\n"
            "Tool history:\n"
            f"{history}\n\n"
            "Remaining budgets:\n"
            f"{remaining_budgets}\n"
            "Note: `diagnostic_steps_remaining` is a trace/debug counter derived from the configured total-call budget. "
            "It does not by itself block further tool calls.\n"
            f"Need localized evidence: {need_localized_evidence}\n"
            f"Quantity target: {quantity_target}\n"
            f"Localized region count: {localized_region_count}\n"
            f"Spatial evidence acquired (geometry/depth): {spatial_evidence_acquired}\n"
            f"Budget exhausted: {budget_exhausted}\n\n"
            "Stage 1 only defines the target semantics. "
            "Interpret the target under the original caption and counterfactual focus above. "
            "You must decide whether to use grounding, segmentation, crop-based semantic inspection, geometry, or depth, "
            "and if you call geometry or depth you must emit the full structured query in the tool arguments.\n\n"
            "Choose the single best next action."
        )

    def _compact_tool_history_for_prompt(self, tool_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for item in tool_history:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind", "")).strip().lower()
            if kind == "decision":
                compact.append(self._compact_decision_history_item(item))
            elif kind == "observation":
                compact.append(self._compact_observation_history_item(item))
            elif kind == "timeout":
                compact.append({"kind": "timeout", "summary": self._short_text(item.get("summary"), limit=140)})
        return compact

    def _compact_decision_history_item(self, item: dict[str, Any]) -> dict[str, Any]:
        expert_name = str(item.get("expert_name", "")).strip()
        compact = {
            "kind": "decision",
            "turn_index": item.get("turn_index"),
            "action_type": str(item.get("action_type", "")).strip(),
            "action_intent": str(item.get("action_intent", "")).strip(),
            "expert_name": expert_name,
        }
        query = self._compact_decision_arguments_for_prompt(expert_name=expert_name, arguments=item.get("arguments"))
        if query:
            compact["query"] = query
        return compact

    def _compact_observation_history_item(self, item: dict[str, Any]) -> dict[str, Any]:
        compact = {
            "kind": "observation",
            "expert_name": str(item.get("expert_name", "")).strip(),
            "status": str(item.get("status", "")).strip(),
            "verdict": str(item.get("verdict", "")).strip(),
            "confidence": self._rounded_score(item.get("confidence")),
            "summary": self._short_text(item.get("summary"), limit=160),
        }
        region_ids = self._coerce_region_id_list(item.get("region_ids"))
        if region_ids:
            compact["region_ids"] = region_ids
        for key in (
            "participant_slot",
            "sam_mode",
            "region_count",
            "selected_option",
            "count_mode",
            "count_reliability",
            "observed_count",
            "expected_count",
        ):
            value = item.get(key)
            if value is not None and str(value).strip():
                compact[key] = value
        return compact

    def _compact_decision_arguments_for_prompt(self, *, expert_name: str, arguments: Any) -> dict[str, Any]:
        if not isinstance(arguments, dict):
            return {}
        grounder_name = self.expert_registry.get_name_by_kind("grounder")
        segmenter_name = self.expert_registry.get_name_by_kind("segmenter")
        crop_name = self.expert_registry.get_name_by_kind("crop_vlm")
        geometry_name = self.expert_registry.get_name_by_kind("geometry")
        depth_name = self.expert_registry.get_name_by_kind("depth")
        text_name = self.expert_registry.get_name_by_kind("text")
        if expert_name == grounder_name:
            return {
                "query_phrase": self._short_text(arguments.get("query_phrase"), limit=80),
                "participant_slot": str(arguments.get("participant_slot", "")).strip(),
            }
        if expert_name == segmenter_name:
            return {
                "region_ids": self._coerce_region_id_list(arguments.get("region_ids")),
                "participant_slot": str(arguments.get("participant_slot", "")).strip(),
                "sam_mode": str(arguments.get("sam_mode", "")).strip(),
                "label_hint": self._short_text(arguments.get("label_hint"), limit=80),
            }
        if expert_name == crop_name:
            crop_query = arguments.get("crop_query")
            return {
                "region_ids": self._coerce_region_id_list(arguments.get("region_ids")),
                "anchor_region_ids": self._coerce_region_id_list(arguments.get("anchor_region_ids")),
                "primitive_type": str(crop_query.get("primitive_type", "")).strip() if isinstance(crop_query, dict) else "",
                "question": self._short_text(crop_query.get("question"), limit=120) if isinstance(crop_query, dict) else "",
                "view_mode": str(arguments.get("view_mode", "")).strip(),
            }
        if expert_name == geometry_name:
            geometry_query = arguments.get("geometry_query")
            if not isinstance(geometry_query, dict):
                return {}
            return {
                "op": str(geometry_query.get("op", "")).strip(),
                "subject_region_ids": self._coerce_region_id_list(geometry_query.get("subject_region_ids")),
                "object_region_ids": self._coerce_region_id_list(geometry_query.get("object_region_ids")),
                "expected_count": geometry_query.get("expected_count"),
            }
        if expert_name == depth_name:
            depth_query = arguments.get("depth_query")
            if not isinstance(depth_query, dict):
                return {}
            return {
                "op": str(depth_query.get("op", "")).strip(),
                "subject_region_ids": self._coerce_region_id_list(depth_query.get("subject_region_ids")),
                "object_region_ids": self._coerce_region_id_list(depth_query.get("object_region_ids")),
            }
        if expert_name == text_name:
            text_query = arguments.get("text_query")
            if not isinstance(text_query, dict):
                return {}
            return {
                "region_ids": self._coerce_region_id_list(text_query.get("region_ids")),
                "expected_text": self._short_text(text_query.get("expected_text"), limit=80),
            }
        return {}

    def _compact_region_memory_for_prompt(self, region_memory: list[dict[str, Any]]) -> list[dict[str, Any]]:
        compact: list[dict[str, Any]] = []
        for item in region_memory:
            if not isinstance(item, dict):
                continue
            compact_item = {
                "region_id": str(item.get("region_id", "")).strip(),
                "role": str(item.get("role", "")).strip(),
                "label": str(item.get("label", "")).strip(),
                "source_expert": str(item.get("source_expert", "")).strip(),
                "has_mask": bool(item.get("has_mask") or item.get("mask_path")),
                "has_bbox": bool(item.get("has_bbox")) or self._bbox_like(item.get("bbox")),
                "geometry_ready": bool(item.get("geometry_ready"))
                or bool(item.get("has_mask") or item.get("mask_path"))
                or bool(item.get("has_bbox"))
                or self._bbox_like(item.get("bbox")),
                "geometry_source": str(item.get("geometry_source", "")).strip(),
                "confidence": self._rounded_score(item.get("confidence")),
            }
            compact.append({key: value for key, value in compact_item.items() if value not in {"", None}})
        return compact

    def _coerce_region_id_list(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    def _short_text(self, value: Any, *, limit: int) -> str:
        text = str(value or "").strip()
        if len(text) <= limit:
            return text
        return f"{text[: max(0, limit - 3)]}..."

    def _rounded_score(self, value: Any) -> float | None:
        if value is None:
            return None
        try:
            return round(float(value), 3)
        except (TypeError, ValueError):
            return None

    def _bbox_like(self, value: Any) -> bool:
        return isinstance(value, list) and len(value) == 4

    def _coerce_decision(
        self,
        payload: Any,
        *,
        target: VerificationTarget,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
    ) -> PlannerDecision:
        if not isinstance(payload, dict):
            payload = {}
        action_type = normalize_action_type(payload.get("action_type"))
        action_intent = normalize_action_intent(payload.get("action_intent"), action_type=action_type)
        expert_name = self.expert_registry.resolve_name(payload.get("expert_name"))
        arguments = payload.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {}
        if action_type == "call_expert" and not expert_name:
            action_type = "finalize"
            action_intent = "finalize_from_evidence"
        arguments = self._sanitize_arguments(action_type=action_type, expert_name=expert_name, arguments=arguments)
        action_type, action_intent, expert_name, arguments, repair_note = self._repair_text_exact_decision(
            action_type=action_type,
            action_intent=action_intent,
            expert_name=expert_name,
            arguments=arguments,
            target=target,
            region_memory=region_memory,
            participant_memory=participant_memory,
        )
        justification = str(payload.get("justification", "")).strip()
        if repair_note:
            justification = f"{justification} [{repair_note}]".strip()
        return PlannerDecision(
            action_type=action_type,
            action_intent=action_intent,
            expert_name=expert_name,
            arguments={str(key): value for key, value in arguments.items()},
            justification=justification,
            final_status=normalize_final_status(payload.get("final_status")),
            confidence=clamp_score(payload.get("confidence"), default=0.5),
            rationale=str(payload.get("rationale", "")).strip(),
            evidence_summary=self._coerce_string_list(payload.get("evidence_summary"), limit=6),
            backend=self.client.metadata(fallback_used=False, backend_type="stage2_target_planner"),
            raw_response=payload,
        )

    def _repair_text_exact_decision(
        self,
        *,
        action_type: str,
        action_intent: str,
        expert_name: str,
        arguments: dict[str, Any],
        target: VerificationTarget,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
    ) -> tuple[str, str, str, dict[str, Any], str]:
        text_name = self.expert_registry.get_name_by_kind("text")
        if action_type != "call_expert" or expert_name != text_name:
            return action_type, action_intent, expert_name, arguments, ""
        text_query = arguments.get("text_query") if isinstance(arguments.get("text_query"), dict) else {}
        region_ids = self._coerce_region_id_list(text_query.get("region_ids"))
        if not region_ids:
            region_ids = self._candidate_text_region_ids(
                region_memory=region_memory,
                participant_memory=participant_memory,
            )
        expected_text = str(text_query.get("expected_text") or target.expected_text or "").strip()
        allow_near_miss_reread = bool(text_query.get("allow_near_miss_reread", True))
        if region_ids:
            repaired = {
                "text_query": {
                    "region_ids": region_ids,
                    "expected_text": expected_text,
                    "allow_near_miss_reread": allow_near_miss_reread,
                }
            }
            return action_type, action_intent, expert_name, repaired, "planner_text_query_repaired"
        grounder_name = self.expert_registry.get_name_by_kind("grounder")
        localization_phrase = self._build_text_localization_phrase(target=target)
        repaired = {
            "query_phrase": localization_phrase,
            "role": "text_region",
            "participant_slot": "text",
            "max_regions": min(max(self.runtime_config.grounder_max_regions, 1), 4),
        }
        return (
            "call_expert",
            "initial_localization",
            grounder_name,
            repaired,
            "planner_text_exact_rerouted_to_localization",
        )

    def _candidate_text_region_ids(
        self,
        *,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
    ) -> list[str]:
        preferred_ids: list[str] = []
        seen: set[str] = set()
        for slot_name, slot_region_ids in participant_memory.items():
            slot_text = str(slot_name or "").strip().lower()
            if "text" not in slot_text and "label" not in slot_text:
                continue
            for region_id in slot_region_ids:
                region_text = str(region_id or "").strip()
                if region_text and region_text not in seen:
                    preferred_ids.append(region_text)
                    seen.add(region_text)
        if preferred_ids:
            return preferred_ids[:3]
        textish_ids: list[str] = []
        fallback_ids: list[str] = []
        text_markers = {
            "text",
            "label",
            "logo",
            "sign",
            "banner",
            "poster",
            "book",
            "screen",
            "shirt",
            "jersey",
            "package",
            "packaging",
            "bottle",
            "box",
            "page",
        }
        for region in region_memory:
            if not isinstance(region, dict):
                continue
            region_id = str(region.get("region_id", "")).strip()
            if not region_id or region_id in seen or not self._region_is_localized(region):
                continue
            tokens = " ".join(
                str(region.get(key, "")).strip().lower()
                for key in ("role", "label", "source_expert")
            )
            if any(marker in tokens for marker in text_markers):
                textish_ids.append(region_id)
                seen.add(region_id)
            else:
                fallback_ids.append(region_id)
                seen.add(region_id)
        selected = textish_ids[:3]
        if selected:
            return selected
        return fallback_ids[:2]

    def _build_text_localization_phrase(self, *, target: VerificationTarget) -> str:
        expected_text = str(target.expected_text or "").strip()
        if target.context_anchor:
            context_words = [word for word in str(target.context_anchor).strip().split() if word][:4]
            if context_words:
                context_phrase = " ".join(context_words)
                if "text" not in context_phrase.lower():
                    return f"{context_phrase} text"
                return context_phrase
        summary_text = str(target.summary or "").strip().lower()
        if any(token in summary_text for token in {"shirt", "clothes", "jersey"}):
            return "shirt text"
        if any(token in summary_text for token in {"sign", "banner", "poster", "billboard"}):
            return "sign text"
        if any(token in summary_text for token in {"book", "page", "cover"}):
            return "book text"
        if expected_text:
            short_expected = " ".join(expected_text.split()[:3]).strip()
            if short_expected:
                return f"text {short_expected}"[:60].strip()
        return "visible text"

    def _sanitize_arguments(self, *, action_type: str, expert_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if action_type != "call_expert" or not expert_name:
            return {}
        allowed_by_kind = {
            self.expert_registry.get_name_by_kind("grounder"): {"query_phrase", "role", "participant_slot", "max_regions"},
            self.expert_registry.get_name_by_kind("segmenter"): {
                "region_ids",
                "participant_slot",
                "max_regions",
                "label_hint",
                "sam_mode",
                "point_plan",
            },
            self.expert_registry.get_name_by_kind("crop_vlm"): {
                "region_ids",
                "anchor_region_ids",
                "max_crops",
                "crop_query",
                "view_mode",
                "context_padding",
            },
            self.expert_registry.get_name_by_kind("geometry"): {"geometry_query"},
            self.expert_registry.get_name_by_kind("depth"): {"depth_query"},
            self.expert_registry.get_name_by_kind("text"): {"text_query"},
        }
        allowed = allowed_by_kind.get(expert_name)
        if not allowed:
            return {}
        sanitized = {
            str(key): value
            for key, value in arguments.items()
            if str(key) in allowed
        }
        if expert_name == self.expert_registry.get_name_by_kind("segmenter"):
            sanitized["sam_mode"] = normalize_sam_mode(sanitized.get("sam_mode"))
        return sanitized

    def _needs_localized_evidence(
        self,
        *,
        target: VerificationTarget,
        region_memory: list[dict[str, Any]],
        participant_memory: dict[str, list[str]],
    ) -> bool:
        if target.verification_mode in {"geometry", "depth"}:
            return True
        if target.verification_scope == "global" and not target.strict_needed and not target.mandatory_reasons:
            return False
        if target.expected_count is not None:
            return True
        if participant_memory:
            return False
        if target.verification_scope in {"local", "anchored", "text"}:
            return True
        if target.target_type in {"exact_count", "key_relation", "counterfactual_focal", "main_subject"}:
            return True
        if target.strict_needed or target.mandatory_reasons:
            return True
        return not any(self._region_is_localized(region) for region in region_memory)

    def _coerce_string_list(self, value: Any, *, limit: int) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item) for item in value if str(item).strip()][:limit]

    def _region_is_localized(self, region: dict[str, Any]) -> bool:
        if bool(region.get("mask_path") or region.get("has_mask")):
            return True
        bbox = region.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return False
        try:
            x1, y1, x2, y2 = [float(value) for value in bbox]
        except (TypeError, ValueError):
            return False
        return not (x1 <= 0.02 and y1 <= 0.02 and x2 >= 0.98 and y2 >= 0.98)
