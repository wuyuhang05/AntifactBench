from __future__ import annotations

import json
import re
from dataclasses import replace

from autoeval.common.json_utils import to_jsonable
from autoeval.data.scene_graph_loader import (
    SceneGraph,
    scene_graph_counterfactual_focus_block,
    scene_graph_prompt_block,
)
from autoeval.llm.gpt_client import RepoGPTClient
from autoeval.stage1.schemas import (
    CoverageUnit,
    HolisticReview,
    VerificationTarget,
    normalize_evidence_role,
    normalize_focality,
    normalize_priority,
    normalize_stage1_status,
    normalize_verification_mode,
    normalize_verification_scope,
    priority_rank,
)
from prompts.stage1.target_proposal import (
    DEFAULT_STAGE1_TARGET_PROPOSAL_PROMPT_VARIANT,
    build_stage1_target_proposal_system_prompt,
    build_stage1_target_repair_system_prompt,
    normalize_stage1_target_proposal_prompt_variant,
)


class TargetProposer:
    def __init__(
        self,
        client: RepoGPTClient,
        *,
        max_targets: int = 6,
        prompt_variant: str = DEFAULT_STAGE1_TARGET_PROPOSAL_PROMPT_VARIANT,
    ) -> None:
        self.client = client
        self.max_targets = max_targets
        self.prompt_variant = normalize_stage1_target_proposal_prompt_variant(prompt_variant)
        self.system_prompt = build_stage1_target_proposal_system_prompt(self.prompt_variant)
        self.repair_system_prompt = build_stage1_target_repair_system_prompt(self.prompt_variant)

    def _uses_visual_balanced_variant(self) -> bool:
        return self.prompt_variant == "core_disambig_visual_balanced"

    def propose(self, *, scene_graph: SceneGraph, holistic_review: HolisticReview) -> dict:
        if not self.client.available():
            raise RuntimeError("Stage 1 target proposal requires configured model credentials.")
        payload = self.client.generate_json(
            system_prompt=self.system_prompt,
            user_text=self._build_user_text(scene_graph=scene_graph, holistic_review=holistic_review),
            max_output_tokens=self.client.config.max_output_tokens,
        ) or {}
        coverage_audit = self._coerce_coverage_audit(payload.get("coverage_audit"))
        targets = self._coerce_targets(payload.get("targets", []), coverage_units=coverage_audit["units"])
        coverage_audit, targets = self._repair_if_needed(
            scene_graph=scene_graph,
            holistic_review=holistic_review,
            coverage_audit=coverage_audit,
            targets=targets,
        )
        backend = self.client.metadata(fallback_used=False, backend_type="stage1_target_proposal")

        targets = self._normalize_targets(
            scene_graph=scene_graph,
            holistic_review=holistic_review,
            coverage_units=coverage_audit["units"],
            targets=targets,
        )
        targets = self._soften_optional_targets(targets)
        direct_resolution = self._build_direct_resolution(
            scene_graph=scene_graph,
            holistic_review=holistic_review,
            targets=targets,
            coverage_units=coverage_audit["units"],
        )
        selected_targets, skipped_targets, overflow = self._select_targets(
            targets,
            coverage_audit["units"],
            direct_resolution=direct_resolution,
        )
        if selected_targets and direct_resolution.get("enabled"):
            direct_resolution = {
                "enabled": False,
                "suggested_label": "",
                "reason_code": "needs_stage2",
                "rationale": "At least one hard prompt-grounded target still requires Stage 2 verification.",
                "blocked_by": ["selected_targets_present"],
            }
        selected_targets = [replace(target, selected_for_stage2=True, backend=backend) for target in selected_targets]
        skipped_targets = [replace(target, selected_for_stage2=False, backend=backend) for target in skipped_targets]
        return {
            "selected_targets": selected_targets,
            "skipped_targets": skipped_targets,
            "coverage_audit": {
                "units": coverage_audit["units"],
                "notes": coverage_audit["notes"],
            },
            "metadata": {
                "max_targets": self.max_targets,
                "budget_overflow": overflow,
                "direct_resolution": direct_resolution,
                "backend": backend,
            },
        }

    def _build_user_text(self, *, scene_graph: SceneGraph, holistic_review: HolisticReview) -> str:
        reasoning_trace = scene_graph.raw.get("reasoning_trace") or {}
        final_summary = reasoning_trace.get("final_summary") or {}
        return (
            f"Target budget: {self.max_targets}\n\n"
            "Stage 1 holistic review:\n"
            f"- label: {holistic_review.overall_alignment_label}\n"
            f"- score: {holistic_review.overall_alignment_score}\n"
            f"- rationale: {holistic_review.overall_rationale}\n"
            f"- major_matches: {holistic_review.major_matches}\n"
            f"- major_mismatches: {holistic_review.major_mismatches}\n"
            f"- suspicious: {holistic_review.suspicious_areas}\n"
            f"- uncertain: {holistic_review.uncertain_areas}\n\n"
            "Scene graph:\n"
            f"{scene_graph_prompt_block(scene_graph)}\n\n"
            f"{scene_graph_counterfactual_focus_block(scene_graph)}\n\n"
            "Reasoning trace final summary:\n"
            f"{json.dumps(final_summary, ensure_ascii=True, sort_keys=True)}\n"
        )

    def _build_repair_user_text(
        self,
        *,
        scene_graph: SceneGraph,
        holistic_review: HolisticReview,
        coverage_audit: dict,
        targets: list[VerificationTarget],
        missing_unit_ids: list[str],
    ) -> str:
        return (
            f"{self._build_user_text(scene_graph=scene_graph, holistic_review=holistic_review)}\n"
            "Initial coverage audit:\n"
            f"{json.dumps(to_jsonable(coverage_audit), ensure_ascii=True, sort_keys=True)}\n\n"
            "Initial targets:\n"
            f"{json.dumps([self._target_as_prompt_dict(item) for item in targets], ensure_ascii=True, sort_keys=True)}\n\n"
            "Repair requirement:\n"
            f"- Missing required coverage units: {missing_unit_ids}\n"
            "- Return a corrected full JSON object with `coverage_audit` and `targets`.\n"
        )

    def _repair_if_needed(
        self,
        *,
        scene_graph: SceneGraph,
        holistic_review: HolisticReview,
        coverage_audit: dict,
        targets: list[VerificationTarget],
    ) -> tuple[dict, list[VerificationTarget]]:
        missing_unit_ids = self._missing_required_units(coverage_units=coverage_audit["units"], targets=targets)
        if not missing_unit_ids:
            return coverage_audit, targets
        payload = self.client.generate_json(
            system_prompt=self.repair_system_prompt,
            user_text=self._build_repair_user_text(
                scene_graph=scene_graph,
                holistic_review=holistic_review,
                coverage_audit=coverage_audit,
                targets=targets,
                missing_unit_ids=missing_unit_ids,
            ),
            max_output_tokens=self.client.config.max_output_tokens,
        ) or {}
        repaired_coverage = self._coerce_coverage_audit(payload.get("coverage_audit"))
        repaired_targets = self._coerce_targets(payload.get("targets", []), coverage_units=repaired_coverage["units"])
        if self._missing_required_units(coverage_units=repaired_coverage["units"], targets=repaired_targets):
            return coverage_audit, targets
        return repaired_coverage, repaired_targets

    def _coerce_coverage_audit(self, payload: object) -> dict:
        if not isinstance(payload, dict):
            return {"units": [], "notes": []}
        units: list[CoverageUnit] = []
        for index, item in enumerate(payload.get("units", []), start=1):
            if not isinstance(item, dict):
                continue
            unit_id = str(item.get("unit_id") or f"coverage_unit_{index}").strip()
            category = self._normalize_coverage_category(item.get("category"))
            units.append(
                CoverageUnit(
                    unit_id=unit_id,
                    category=category,
                    summary=str(item.get("summary", "")).strip(),
                    graph_refs=[str(ref) for ref in item.get("graph_refs", []) if str(ref).strip()],
                    required=bool(item.get("required", True)),
                    rationale=str(item.get("rationale", "")).strip(),
                )
            )
        return {
            "units": units,
            "notes": [str(item) for item in payload.get("notes", [])][:8],
        }

    def _coerce_targets(self, payload_targets: list[dict], *, coverage_units: list[CoverageUnit]) -> list[VerificationTarget]:
        by_unit = {unit.unit_id: unit for unit in coverage_units}
        targets: list[VerificationTarget] = []
        for index, item in enumerate(payload_targets, start=1):
            if not isinstance(item, dict):
                continue
            target_type = str(item.get("target_type", "supporting_detail")).strip() or "supporting_detail"
            polarity = str(item.get("polarity", "NORMAL")).strip().upper() or "NORMAL"
            coverage_unit_ids = [
                unit_id
                for unit_id in [str(raw_id) for raw_id in item.get("coverage_unit_ids", [])]
                if unit_id in by_unit
            ]
            mandatory_reasons = self._normalize_mandatory_reasons(item.get("mandatory_reasons", []))
            for unit_id in coverage_unit_ids:
                unit_category = by_unit[unit_id].category
                if unit_category not in mandatory_reasons:
                    mandatory_reasons.append(unit_category)

            graph_refs = [str(ref) for ref in item.get("graph_refs", []) if str(ref).strip()]
            for unit_id in coverage_unit_ids:
                for ref in by_unit[unit_id].graph_refs:
                    if ref not in graph_refs:
                        graph_refs.append(ref)

            focality = normalize_focality(item.get("focality"))
            if (
                target_type == "supporting_detail"
                and focality == "focal"
                and polarity == "NORMAL"
                and "ood_antifact" not in mandatory_reasons
                and "explicit_count" not in mandatory_reasons
            ):
                focality = "supporting"
            evidence_role = normalize_evidence_role(
                item.get("evidence_role"),
                focality=focality,
                target_type=target_type,
            )
            contrastive_alternatives = [
                str(raw_item).strip()
                for raw_item in item.get("contrastive_alternatives", [])
                if str(raw_item).strip()
            ][:2]

            targets.append(
                VerificationTarget(
                    target_id=str(item.get("target_id") or f"target_{index}").strip(),
                    summary=str(item.get("summary", "")).strip(),
                    target_type=target_type,
                    polarity=polarity,
                    priority=normalize_priority(item.get("priority")),
                    focality=focality,
                    evidence_role=evidence_role,
                    verification_scope=normalize_verification_scope(item.get("verification_scope")),
                    verification_mode=normalize_verification_mode(item.get("verification_mode")),
                    context_anchor=str(item.get("context_anchor", "")).strip(),
                    graph_refs=graph_refs,
                    anchor_refs=[str(ref) for ref in item.get("anchor_refs", []) if str(ref).strip()],
                    strict_needed=bool(item.get("strict_needed", True)),
                    exactness_level=str(item.get("exactness_level", "moderate")).strip().lower() or "moderate",
                    stage1_status=normalize_stage1_status(item.get("stage1_status")),
                    expected_count=self._coerce_expected_count(item.get("expected_count")),
                    expected_text="" if item.get("expected_text") is None else str(item.get("expected_text", "")).strip(),
                    rationale=str(item.get("rationale", "")).strip(),
                    contrastive_alternatives=contrastive_alternatives,
                    coverage_unit_ids=coverage_unit_ids,
                    mandatory_reasons=mandatory_reasons,
                    raw_response=item,
                )
            )
        deduped: list[VerificationTarget] = []
        seen_ids: set[str] = set()
        for target in targets:
            target_id = target.target_id or f"target_{len(seen_ids) + 1}"
            if target_id in seen_ids:
                target_id = f"{target_id}_{len(seen_ids) + 1}"
                target = replace(target, target_id=target_id)
            deduped.append(target)
            seen_ids.add(target_id)
        return deduped

    def _missing_required_units(self, *, coverage_units: list[CoverageUnit], targets: list[VerificationTarget]) -> list[str]:
        required_unit_ids = [unit.unit_id for unit in coverage_units if unit.required]
        covered_unit_ids = {unit_id for target in targets for unit_id in target.coverage_unit_ids}
        return [unit_id for unit_id in required_unit_ids if unit_id not in covered_unit_ids]

    def _target_as_prompt_dict(self, target: VerificationTarget) -> dict:
        return {
            "target_id": target.target_id,
            "summary": target.summary,
            "target_type": target.target_type,
            "polarity": target.polarity,
            "priority": target.priority,
            "focality": target.focality,
            "evidence_role": target.evidence_role,
            "verification_scope": target.verification_scope,
            "verification_mode": target.verification_mode,
            "context_anchor": target.context_anchor,
            "graph_refs": target.graph_refs,
            "anchor_refs": target.anchor_refs,
            "strict_needed": target.strict_needed,
            "exactness_level": target.exactness_level,
            "stage1_status": target.stage1_status,
            "expected_count": target.expected_count,
            "expected_text": target.expected_text,
            "contrastive_alternatives": target.contrastive_alternatives,
            "coverage_unit_ids": target.coverage_unit_ids,
            "mandatory_reasons": target.mandatory_reasons,
            "rationale": target.rationale,
        }

    def _coerce_expected_count(self, value: object) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _normalize_coverage_category(self, value: object) -> str:
        text = str(value or "").strip().lower()
        if text in {"ood_antifact", "explicit_count"}:
            return text
        if "count" in text or "quantity" in text or "number" in text:
            return "explicit_count"
        if "ood" in text or "antifact" in text:
            return "ood_antifact"
        return "ood_antifact"

    def _normalize_mandatory_reasons(self, values: object) -> list[str]:
        if not isinstance(values, list):
            return []
        normalized: list[str] = []
        for value in values:
            category = self._normalize_coverage_category(value)
            if category not in normalized:
                normalized.append(category)
        return normalized

    def _normalize_targets(
        self,
        *,
        scene_graph: SceneGraph,
        holistic_review: HolisticReview,
        coverage_units: list[CoverageUnit],
        targets: list[VerificationTarget],
    ) -> list[VerificationTarget]:
        normalized = [
            self._normalize_target_semantics(
                scene_graph=scene_graph,
                holistic_review=holistic_review,
                target=target,
            )
            for target in targets
        ]
        return self._reassign_hard_anchors(targets=normalized, coverage_units=coverage_units)

    def _normalize_target_semantics(
        self,
        *,
        scene_graph: SceneGraph,
        holistic_review: HolisticReview,
        target: VerificationTarget,
    ) -> VerificationTarget:
        summary = self._normalize_target_summary(target.summary)
        rationale = " ".join(
            item.strip()
            for item in (
                target.rationale,
                *target.contrastive_alternatives,
                *holistic_review.suspicious_areas,
                *holistic_review.uncertain_areas,
            )
            if str(item).strip()
        ).lower()
        exactness_level = target.exactness_level
        strict_needed = target.strict_needed
        broad_semantic_target = self._is_soft_broad_semantic_target(
            target=target,
            summary=summary,
        )
        micro_probe_target = self._is_micro_probe_like_text(summary) or self._is_micro_probe_like_text(target.rationale)
        exhaustive_scope_risk = self._has_exhaustive_scope_risk(
            text=" ".join(part for part in (summary, rationale) if part).strip(),
            verification_scope=target.verification_scope,
            expected_count=target.expected_count,
        )
        preserve_decisive_target = self._requires_decisive_target_preservation(
            target=target,
            summary=summary,
            rationale=rationale,
            exhaustive_scope_risk=exhaustive_scope_risk,
        )
        if self._looks_broad_semantic_target(summary) and exactness_level == "strict":
            exactness_level = "moderate"
        if target.evidence_role != "core":
            if exactness_level == "strict":
                exactness_level = "moderate"
            strict_needed = False
        if self._is_proxy_like_text(target.summary) or self._is_proxy_like_text(rationale):
            if target.evidence_role != "core":
                strict_needed = False
            if exactness_level == "strict":
                exactness_level = "moderate"
        if micro_probe_target and not preserve_decisive_target:
            strict_needed = False
            if exactness_level == "strict":
                exactness_level = "moderate"
        if broad_semantic_target and not preserve_decisive_target:
            strict_needed = False
            if exactness_level == "strict":
                exactness_level = "moderate"
        if target.target_type == "exact_count" and exhaustive_scope_risk and not preserve_decisive_target:
            strict_needed = False
            if exactness_level == "strict":
                exactness_level = "moderate"
        if target.target_type == "supporting_detail" and not preserve_decisive_target:
            strict_needed = False
            if exactness_level == "strict":
                exactness_level = "moderate"
        return replace(
            target,
            summary=summary,
            strict_needed=strict_needed,
            exactness_level=exactness_level,
        )

    def _normalize_target_summary(self, summary: str) -> str:
        text = re.sub(r"\s+", " ", str(summary or "").strip())
        if not text:
            return text
        parenthetical_stripped = self._strip_proxy_parenthetical_text(text)
        lead_stripped = self._strip_proxy_lead_clauses(parenthetical_stripped)
        tail_stripped = self._strip_proxy_tail_clauses(lead_stripped)
        text = self._strip_proxy_with_clauses(tail_stripped)
        text = re.sub(r"\s+while posed in the scene\b", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s+while posed in scene\b", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", text).strip(" ,;")
        if len(text.split()) < 5:
            text = re.sub(r"\s+", " ", lead_stripped).strip(" ,;")
        if text and text[-1] not in ".!?":
            text = f"{text}."
        text = text.replace(" .", ".")
        return text

    def _strip_proxy_parenthetical_text(self, text: str) -> str:
        def _replace(match: re.Match[str]) -> str:
            inner = match.group(1)
            if self._is_proxy_like_text(inner):
                return ""
            return match.group(0)

        return re.sub(r"\(([^()]*)\)", _replace, text)

    def _strip_proxy_lead_clauses(self, text: str) -> str:
        stripped = text
        patterns = (
            r"^(?:overall(?:ly)?\s+)?(?:the\s+)?(?:scene|image)\s+reads\s+as\s+",
            r"^(?:overall(?:ly)?\s+)?(?:the\s+)?(?:scene|image)\s+shows\s+",
            r"^(?:the\s+)?main\s+object\s+reads\s+as\s+",
            r"^(?:a|an|the)\s+single\s+coherent\s+subject\s*:?\s*",
            r"^single\s+coherent\s+subject\s*:?\s*",
        )
        for pattern in patterns:
            stripped = re.sub(pattern, "", stripped, flags=re.IGNORECASE).strip()
        return stripped

    def _strip_proxy_tail_clauses(self, text: str) -> str:
        parts = [part.strip() for part in re.split(r"([,;])", text) if part.strip()]
        if len(parts) <= 1:
            return text
        kept: list[str] = []
        index = 0
        while index < len(parts):
            part = parts[index]
            if part in {",", ";"}:
                index += 1
                continue
            if not kept:
                kept.append(part)
                index += 1
                continue
            if self._is_proxy_like_text(part):
                index += 1
                continue
            separator = ","
            if kept and kept[-1] not in {",", ";"}:
                kept.append(separator)
            kept.append(part)
            index += 1
        collapsed = " ".join(kept)
        collapsed = collapsed.replace(" ,", ",").replace(" ;", ";")
        return collapsed

    def _strip_proxy_with_clauses(self, text: str) -> str:
        patterns = (
            r"\s+with\s+clear\s+[^,.;]+",
            r"\s+with\s+firm\s+[^,.;]+",
            r"\s+with\s+exact\s+[^,.;]+",
            r"\s+with\s+precise\s+[^,.;]+",
            r"\s+showing\s+clear\s+[^,.;]+",
            r"\s+requiring\s+clear\s+[^,.;]+",
            r"\s+requiring\s+exact\s+[^,.;]+",
            r"\s+that\s+clearly\s+[^,.;]+",
        )
        stripped = text
        for pattern in patterns:
            candidate = re.sub(pattern, "", stripped, flags=re.IGNORECASE)
            if candidate != stripped and self._is_proxy_like_text(stripped):
                stripped = candidate
        return stripped

    def _is_proxy_like_text(self, text: str) -> bool:
        lowered = str(text or "").strip().lower()
        if not lowered:
            return False
        proxy_patterns = (
            "reads as",
            "rather than",
            "not just",
            "not only",
            "not merely",
            "merely adjacent",
            "clear cues",
            "occlusion",
            "indentation",
            "wrapping edges",
            "tissue overlap",
            "clean outline",
            "body scale exceeds",
            "overall body scale exceeds",
            "overall arm size",
            "inside the box opening",
            "above or beside",
            "clear interaction",
            "force implication",
            "clear transfer",
            "clear contact",
            "firm contact",
            "mouth contact",
            "touching the mouth",
            "completed transfer",
            "not resting on",
            "not supported by",
            "resting on a surface",
            "surface/support",
            "ground/surface",
            "fully inside",
            "deeply inserted",
            "deeply embedded",
            "exact threshold",
            "threshold proof",
            "perspective-corrected",
            "weight on hands",
            "fully inverted",
            "base support posture",
            "hands as the base support",
            "scene reads as",
            "image reads as",
            "single coherent subject",
            "decorative patch",
            "lighting artifact",
            "source-itself",
            "source itself",
            "overlay",
        )
        return any(pattern in lowered for pattern in proxy_patterns)

    def _is_micro_probe_like_text(self, text: str) -> bool:
        lowered = str(text or "").strip().lower()
        if not lowered:
            return False
        micro_probe_patterns = (
            "boundary cue",
            "boundary cues",
            "occlusion",
            "indentation",
            "wrapping edge",
            "wrapping edges",
            "tissue overlap",
            "clean outline",
            "clear transfer",
            "completed transfer",
            "clear contact",
            "firm contact",
            "mouth contact",
            "touching the mouth",
            "fully inside",
            "inside the opening",
            "threshold proof",
            "exact threshold",
            "body scale exceeds",
            "perspective-corrected",
            "textbook pose",
            "support mechanic",
            "realism",
            "ontology",
        )
        return any(pattern in lowered for pattern in micro_probe_patterns)

    def _looks_broad_semantic_target(self, summary: str) -> bool:
        lowered = summary.lower()
        broad_patterns = (
            "ribbon-like",
            "striped",
            "stripes ",
            "embedded",
            "inset",
            "inserted",
            "reaches into",
            "scoop",
            "scooping out",
            "feeding",
            "feeds",
            "pressing on",
            "supporting",
            "supported by",
            "floating",
            "suspended in the air",
            "handstand",
            "kneeling",
            "crouching",
            "leaning",
            "shaped like",
            "resembles",
        )
        return any(pattern in lowered for pattern in broad_patterns)

    def _has_decisive_summary_pattern(self, summary: str) -> bool:
        lowered = f" {re.sub(r'[^a-z0-9]+', ' ', str(summary or '').strip().lower())} "
        decisive_patterns = (
            " smaller than ",
            " larger than ",
            " bigger than ",
            " more than ",
            " less than ",
            " before ",
            " after ",
            " order ",
            " sequence ",
            " shared ",
            " same ",
            " single ",
            " separate ",
            " two separate ",
            " only ",
            " empty ",
            " none ",
            " all ",
            " without ",
            " no other ",
            " no extra ",
            " text ",
            " letter ",
            " word ",
            " character ",
            " symbol ",
            " logo ",
            " spelled ",
            " silhouette ",
            " outline ",
            " replaced ",
            " replacement ",
            " instead of ",
            " becomes ",
            " turns into ",
            " transformed ",
            " converted into ",
            " cut open ",
            " floating above ",
            " inside ",
            " embedded ",
            " inserted ",
            " inset ",
            " outside ",
            " out of ",
            " pulled out from ",
            " removed from ",
            " comes from ",
            " around ",
            " through ",
            " between ",
        )
        return any(pattern in lowered for pattern in decisive_patterns)

    def _requires_decisive_target_preservation(
        self,
        *,
        target: VerificationTarget,
        summary: str,
        rationale: str,
        exhaustive_scope_risk: bool,
    ) -> bool:
        if target.expected_text:
            return True
        if target.target_type == "exact_count" and exhaustive_scope_risk:
            return False
        if target.expected_count is not None and not exhaustive_scope_risk:
            return True
        return self._has_decisive_summary_pattern(summary)

    def _is_soft_broad_semantic_target(
        self,
        *,
        target: VerificationTarget,
        summary: str,
    ) -> bool:
        return (
            target.target_type in {"key_relation", "main_subject", "counterfactual_focal"}
            and target.expected_count is None
            and not target.expected_text
            and self._looks_broad_semantic_target(summary)
        )

    def _has_exhaustive_scope_risk(self, *, text: str, verification_scope: str, expected_count: int | None) -> bool:
        lowered = str(text or "").strip().lower()
        if not lowered:
            return False
        always_risky_keywords = (
            " all ",
            " every ",
            " none ",
            " empty ",
            " exhaustive ",
            " off-frame ",
            " full image ",
            " whole image ",
            " scene-wide ",
        )
        if any(keyword in f" {lowered} " for keyword in always_risky_keywords):
            return True
        scoped_keywords = (
            " only ",
            " no other ",
            " no extra ",
            " unique ",
            " uniqueness ",
        )
        if verification_scope == "global" and any(keyword in f" {lowered} " for keyword in scoped_keywords):
            return True
        if verification_scope == "global" and expected_count in {0, 1}:
            return True
        return False

    def _reassign_hard_anchors(
        self,
        *,
        targets: list[VerificationTarget],
        coverage_units: list[CoverageUnit],
    ) -> list[VerificationTarget]:
        if not coverage_units:
            return [
                replace(target, coverage_unit_ids=[], mandatory_reasons=[])
                if target.evidence_role != "core"
                else target
                for target in targets
            ]
        unit_to_targets: dict[str, list[VerificationTarget]] = {}
        for target in targets:
            for unit_id in target.coverage_unit_ids:
                unit_to_targets.setdefault(unit_id, []).append(target)
        primary_owner_by_unit: dict[str, str] = {}
        for unit in coverage_units:
            candidates = unit_to_targets.get(unit.unit_id, [])
            if not candidates:
                continue
            primary = sorted(candidates, key=self._coverage_owner_sort_key)[0]
            primary_owner_by_unit[unit.unit_id] = primary.target_id

        reassigned: list[VerificationTarget] = []
        for target in targets:
            if target.evidence_role != "core":
                reassigned.append(replace(target, coverage_unit_ids=[], mandatory_reasons=[]))
                continue
            coverage_unit_ids = [
                unit_id
                for unit_id in target.coverage_unit_ids
                if primary_owner_by_unit.get(unit_id) == target.target_id
            ]
            mandatory_reasons = list(target.mandatory_reasons) if (coverage_unit_ids or not target.coverage_unit_ids) else []
            reassigned.append(
                replace(
                    target,
                    coverage_unit_ids=coverage_unit_ids,
                    mandatory_reasons=mandatory_reasons,
                )
            )
        return reassigned

    def _coverage_owner_sort_key(self, target: VerificationTarget) -> tuple[int, int, int, int, str]:
        target_type_rank = {
            "exact_count": 0,
            "counterfactual_focal": 0,
            "key_relation": 0,
            "main_subject": 1,
            "global_composition": 2,
            "supporting_detail": 3,
        }.get(target.target_type, 2)
        return (
            0 if target.evidence_role == "core" else 1,
            0 if target.focality == "focal" else 1,
            target_type_rank,
            priority_rank(target.priority),
            target.target_id,
        )

    def _soften_optional_targets(self, targets: list[VerificationTarget]) -> list[VerificationTarget]:
        softened: list[VerificationTarget] = []
        for target in targets:
            if not self._should_soften_target(target):
                softened.append(target)
                continue
            softened.append(
                replace(
                    target,
                    priority="medium" if priority_rank(target.priority) < priority_rank("medium") else target.priority,
                    focality="supporting",
                    evidence_role="supporting",
                    strict_needed=False,
                    exactness_level="broad",
                )
            )
        return softened

    def _should_soften_target(self, target: VerificationTarget) -> bool:
        if self._target_has_hard_anchor(target):
            return False
        if target.target_type == "global_composition":
            return False
        if self._is_micro_probe_like_text(target.summary) and target.evidence_role != "core":
            return True
        if target.target_type == "supporting_detail":
            return True
        if self._requires_decisive_target_preservation(
            target=target,
            summary=target.summary,
            rationale=target.rationale,
            exhaustive_scope_risk=self._has_exhaustive_scope_risk(
                text=target.summary,
                verification_scope=target.verification_scope,
                expected_count=target.expected_count,
            ),
        ):
            return False
        if target.evidence_role == "disambiguation":
            return True
        if target.focality == "focal" and target.target_type in {"key_relation", "main_subject"}:
            return self._looks_broad_semantic_target(target.summary)
        return False

    def _target_has_hard_anchor(self, target: VerificationTarget) -> bool:
        return bool(
            target.coverage_unit_ids
            or target.mandatory_reasons
            or target.expected_count is not None
            or target.expected_text
        )

    def _is_hard_clause_target(self, target: VerificationTarget) -> bool:
        exhaustive_scope_risk = self._has_exhaustive_scope_risk(
            text=str(target.summary or "").strip(),
            verification_scope=target.verification_scope,
            expected_count=target.expected_count,
        )
        if target.expected_text:
            return True
        if target.expected_count is not None:
            return not exhaustive_scope_risk
        if target.evidence_role not in {"core", "disambiguation"}:
            return False
        return self._has_decisive_summary_pattern(target.summary)

    def _is_stage2_critical_core_target(self, target: VerificationTarget) -> bool:
        if target.expected_text:
            return True
        exhaustive_scope_risk = self._has_exhaustive_scope_risk(
            text=str(target.summary or "").strip(),
            verification_scope=target.verification_scope,
            expected_count=target.expected_count,
        )
        if target.expected_count is not None:
            return True
        if target.evidence_role != "core" or target.focality != "focal":
            return False
        if exhaustive_scope_risk and not self._has_decisive_summary_pattern(target.summary):
            return False
        return self._has_decisive_summary_pattern(target.summary)

    def _best_support_probe_target(
        self,
        *,
        targets: list[VerificationTarget],
        selected: list[VerificationTarget],
    ) -> VerificationTarget | None:
        if not selected:
            return None
        selected_ids = {target.target_id for target in selected}
        candidates = [
            target
            for target in targets
            if target.target_id not in selected_ids
            and target.evidence_role == "disambiguation"
            and not self._is_hard_clause_target(target)
            and not self._is_micro_probe_like_text(target.summary)
            and not self._is_micro_probe_like_text(target.rationale)
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda target: (
                priority_rank(target.priority),
                0 if target.focality == "focal" else 1,
                target.target_id,
            )
        )
        return candidates[0]

    def _is_visual_balanced_stage2_target(self, target: VerificationTarget) -> bool:
        if target.target_type == "global_composition":
            return False
        if self._is_micro_probe_like_text(target.summary) or self._is_micro_probe_like_text(target.rationale):
            return False
        if target.expected_text or target.expected_count is not None:
            return True
        if target.evidence_role in {"core", "disambiguation"}:
            return True
        if target.verification_mode in {"geometry", "depth", "text"} and target.stage1_status in {"suspicious", "uncertain"}:
            return True
        if (
            target.stage1_status in {"suspicious", "uncertain"}
            and target.target_type in {"counterfactual_focal", "key_relation", "main_subject", "exact_count"}
            and self._has_decisive_summary_pattern(target.summary)
        ):
            return True
        return False

    def _best_visual_balanced_target(
        self,
        *,
        targets: list[VerificationTarget],
        selected: list[VerificationTarget],
    ) -> VerificationTarget | None:
        selected_ids = {target.target_id for target in selected}
        candidates = [
            target
            for target in targets
            if target.target_id not in selected_ids and self._is_visual_balanced_stage2_target(target)
        ]
        if not candidates:
            return None
        mode_rank = {"text": 0, "geometry": 1, "depth": 2, "semantic": 3}
        status_rank = {"suspicious": 0, "uncertain": 1, "supported": 2}
        role_rank = {"core": 0, "disambiguation": 1, "supporting": 2}
        type_rank = {
            "exact_count": 0,
            "counterfactual_focal": 1,
            "key_relation": 1,
            "main_subject": 2,
            "supporting_detail": 3,
            "global_composition": 4,
        }
        candidates.sort(
            key=lambda target: (
                role_rank.get(target.evidence_role, 2),
                0 if target.focality == "focal" else 1,
                0 if target.expected_text else 1,
                0 if target.expected_count is not None else 1,
                status_rank.get(target.stage1_status, 1),
                mode_rank.get(target.verification_mode, 3),
                type_rank.get(target.target_type, 3),
                priority_rank(target.priority),
                target.target_id,
            )
        )
        return candidates[0]

    def _balanced_selected_target_sort_key(self, target: VerificationTarget) -> tuple[int, int, int, int, int, int, str]:
        role_rank = {"core": 0, "disambiguation": 1, "supporting": 2}
        return (
            role_rank.get(target.evidence_role, 2),
            0 if target.focality == "focal" else 1,
            0 if target.expected_count is not None else 1,
            0 if target.expected_text else 1,
            0 if self._target_has_hard_anchor(target) else 1,
            priority_rank(target.priority),
            target.target_id,
        )

    def _best_broad_fallback_target(self, targets: list[VerificationTarget]) -> VerificationTarget | None:
        if not targets:
            return None
        candidates = [
            target
            for target in targets
            if not self._is_micro_probe_like_text(target.summary)
            and not self._is_micro_probe_like_text(target.rationale)
        ] or list(targets)
        candidates.sort(
            key=lambda target: (
                0 if target.evidence_role == "core" else 1,
                0 if target.focality == "focal" else 1,
                {
                    "counterfactual_focal": 0,
                    "key_relation": 0,
                    "main_subject": 1,
                    "global_composition": 2,
                    "supporting_detail": 3,
                }.get(target.target_type, 2),
                priority_rank(target.priority),
                target.target_id,
            )
        )
        return candidates[0]

    def _build_direct_resolution(
        self,
        *,
        scene_graph: SceneGraph,
        holistic_review: HolisticReview,
        targets: list[VerificationTarget],
        coverage_units: list[CoverageUnit],
    ) -> dict[str, object]:
        del scene_graph, coverage_units
        stage1_label = str(holistic_review.overall_alignment_label or "").strip().lower()
        stage1_score = float(holistic_review.overall_alignment_score)
        hard_targets = [target for target in targets if self._is_hard_clause_target(target)]
        stage2_critical_targets = [
            target
            for target in targets
            if self._is_stage2_critical_core_target(target)
        ]
        blocked_by: list[str] = []
        if holistic_review.major_mismatches:
            blocked_by.append("major_mismatches_present")
        if hard_targets:
            blocked_by.extend(f"hard_target:{target.target_id}" for target in hard_targets[:6])
        extra_stage2_critical_ids = [
            target.target_id
            for target in stage2_critical_targets
            if target.target_id not in {item.target_id for item in hard_targets}
        ]
        if extra_stage2_critical_ids:
            blocked_by.extend(f"stage2_critical:{target_id}" for target_id in extra_stage2_critical_ids[:6])
        if self._uses_visual_balanced_variant():
            balanced_stage2_targets = [
                target
                for target in targets
                if self._is_visual_balanced_stage2_target(target)
            ]
            if balanced_stage2_targets:
                blocked_by.extend(
                    f"balanced_stage2:{target.target_id}"
                    for target in balanced_stage2_targets[:6]
                )
        if stage1_label not in {"pass", "partial"}:
            blocked_by.append(f"stage1_label={stage1_label or 'unknown'}")
        exact_only_blocked_by = self._direct_exact_blockers(
            holistic_review=holistic_review,
            targets=targets,
        )
        if not blocked_by and not exact_only_blocked_by and stage1_label == "pass" and stage1_score >= 0.86:
            return {
                "enabled": True,
                "suggested_rating": 4,
                "suggested_label": "EXACT",
                "reason_code": "direct_exact",
                "rationale": (
                    "Stage 1 already supports the prompt-level reading strongly, no major mismatch is recorded, "
                    "and no hard prompt-grounded clause remains that requires Stage 2 verification."
                ),
                "blocked_by": [],
            }
        if not blocked_by and exact_only_blocked_by and stage1_label == "pass":
            return {
                "enabled": False,
                "suggested_rating": None,
                "suggested_label": "",
                "reason_code": "needs_stage2",
                "rationale": (
                    "Stage 1 exact shortcut is disabled when suspicious/uncertain areas or focal prompt-core "
                    "targets still indicate localized verification risk."
                ),
                "blocked_by": exact_only_blocked_by,
            }
        if not blocked_by and stage1_label == "partial" and stage1_score >= 0.78:
            return {
                "enabled": True,
                "suggested_rating": 3,
                "suggested_label": "SLIGHT_DEVIATION",
                "reason_code": "direct_slight",
                "rationale": (
                    "Stage 1 indicates the prompt-level reading is broadly present and the remaining issues are not "
                    "hard prompt-grounded clauses, so this case can be adjudicated without Stage 2."
                ),
                "blocked_by": [],
            }
        if stage1_score < 0.78:
            blocked_by.append(f"stage1_score={round(stage1_score, 4)}")
        return {
            "enabled": False,
            "suggested_rating": None,
            "suggested_label": "",
            "reason_code": "needs_stage2",
            "rationale": "Stage 1 is not reliable enough for direct resolution.",
            "blocked_by": blocked_by,
        }

    def _direct_exact_blockers(
        self,
        *,
        holistic_review: HolisticReview,
        targets: list[VerificationTarget],
    ) -> list[str]:
        blockers: list[str] = []
        suspicious_areas = [str(item).strip() for item in (holistic_review.suspicious_areas or []) if str(item).strip()]
        uncertain_areas = [str(item).strip() for item in (holistic_review.uncertain_areas or []) if str(item).strip()]
        if suspicious_areas:
            blockers.append("stage1_suspicious_areas_present")

        focal_core_targets = [
            target
            for target in targets
            if target.focality == "focal"
            and target.evidence_role == "core"
        ]
        if uncertain_areas and focal_core_targets:
            blockers.append("stage1_uncertain_areas_present")
        if focal_core_targets:
            blockers.extend(f"focal_core_target:{target.target_id}" for target in focal_core_targets[:6])
        return blockers

    def _select_targets(
        self,
        targets: list[VerificationTarget],
        coverage_units: list[CoverageUnit],
        *,
        direct_resolution: dict[str, object] | None = None,
    ) -> tuple[list[VerificationTarget], list[VerificationTarget], bool]:
        soft_cap = min(self.max_targets, 3) if self._uses_visual_balanced_variant() else self.max_targets
        hard_targets = [target for target in targets if self._is_hard_clause_target(target)]
        hard_targets.sort(
            key=lambda target: (
                priority_rank(target.priority),
                0 if target.evidence_role == "core" else 1,
                0 if target.focality == "focal" else 1,
                target.target_id,
            )
        )
        selected = hard_targets[:]
        overflow = len(hard_targets) > self.max_targets
        if not bool((direct_resolution or {}).get("enabled")):
            while len(selected) < self.max_targets:
                uncovered_core = self._best_uncovered_critical_core_target(
                    targets=targets,
                    coverage_units=coverage_units,
                    selected=selected,
                )
                if uncovered_core is None:
                    break
                selected.append(uncovered_core)
        if self._uses_visual_balanced_variant():
            while len(selected) < soft_cap:
                balanced_target = self._best_visual_balanced_target(targets=targets, selected=selected)
                if balanced_target is None:
                    break
                selected.append(balanced_target)
        if len(selected) < soft_cap:
            support_probe = self._best_support_probe_target(targets=targets, selected=selected)
            if support_probe is not None:
                selected.append(support_probe)
        if self._uses_visual_balanced_variant():
            selected.sort(key=self._balanced_selected_target_sort_key)
        if not selected:
            if bool((direct_resolution or {}).get("enabled")):
                selected = []
            else:
                fallback = self._best_broad_fallback_target(targets)
                selected = [fallback] if fallback is not None else []
        selected_ids = {target.target_id for target in selected}
        skipped = [target for target in targets if target.target_id not in selected_ids]
        return selected, skipped, overflow

    def _is_decisive_target(self, target: VerificationTarget) -> bool:
        return self._is_hard_clause_target(target)

    def _best_uncovered_critical_core_target(
        self,
        *,
        targets: list[VerificationTarget],
        coverage_units: list[CoverageUnit],
        selected: list[VerificationTarget],
    ) -> VerificationTarget | None:
        selected_ids = {target.target_id for target in selected}
        covered_unit_ids = {
            unit_id
            for target in selected
            for unit_id in target.coverage_unit_ids
        }
        candidate_targets = [
            target
            for target in targets
            if target.target_id not in selected_ids
            and self._is_stage2_critical_core_target(target)
            and target.coverage_unit_ids
            and not self._is_micro_probe_like_text(target.summary)
        ]
        if not candidate_targets:
            return None
        required_unit_ids = {unit.unit_id for unit in coverage_units if unit.required}
        candidate_targets = [
            target
            for target in candidate_targets
            if any(
                unit_id in required_unit_ids and unit_id not in covered_unit_ids
                for unit_id in target.coverage_unit_ids
            )
        ]
        if not candidate_targets:
            return None
        candidate_targets.sort(
            key=lambda target: (
                -sum(
                    1
                    for unit_id in target.coverage_unit_ids
                    if unit_id in required_unit_ids and unit_id not in covered_unit_ids
                ),
                priority_rank(target.priority),
                0 if target.target_type in {"counterfactual_focal", "key_relation", "main_subject"} else 1,
                target.target_id,
            )
        )
        return candidate_targets[0]
