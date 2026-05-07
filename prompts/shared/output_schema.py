HOLISTIC_REVIEW_SCHEMA = """
Return JSON with:
{
  "overall_alignment_label": "pass|partial|fail|uncertain",
  "overall_alignment_score": 0.0,
  "overall_rationale": "short paragraph",
  "major_matches": ["broad match item"],
  "major_mismatches": ["prompt-grounded broad mismatch item; do not invent extra requirements beyond the caption/scene-graph contract"],
  "suspicious_areas": ["diagnostic follow-up item tied to a real prompt clause or explicitly marked as diagnostic-only; should not dominate the broad score by default"],
  "uncertain_areas": ["prompt-grounded unresolved detail that should not collapse the broad score on its own"]
}
"""

TARGET_PROPOSAL_SCHEMA = """
Return JSON with:
{
  "coverage_audit": {
    "units": [
      {
        "unit_id": "string",
        "category": "ood_antifact|explicit_count",
        "summary": "mandatory coverage item detected from the scene graph",
        "graph_refs": ["n_1", "e_2"],
        "required": true,
        "rationale": "why this unit must be covered"
      }
    ],
    "notes": ["short note about compression or ambiguity"]
  },
  "targets": [
    {
      "target_id": "string",
      "summary": "context-preserving target summary",
      "target_type": "global_composition|main_subject|key_relation|counterfactual_focal|exact_count|supporting_detail",
      "polarity": "NORMAL|OOD|ANTIFACT",
      "priority": "critical|high|medium|low",
      "focality": "focal|supporting",
      "evidence_role": "core|disambiguation|supporting",
      "verification_scope": "local|anchored|global|text",
      "verification_mode": "semantic|geometry|depth|text",
      "context_anchor": "short anchor phrase",
      "graph_refs": ["n_1", "e_2"],
      "anchor_refs": ["n_3"],
      "strict_needed": true,
      "exactness_level": "broad|moderate|strict",
      "stage1_status": "supported|suspicious|uncertain",
      "expected_count": 2,
      "expected_text": "optional exact text string when the target is text-bearing",
      "contrastive_alternatives": ["most likely confusable alternative interpretation"],
      "coverage_unit_ids": ["unit_1"],
      "mandatory_reasons": ["ood_antifact", "explicit_count"],
      "rationale": "why this target matters"
    }
  ]
}
"""

QUERY_PACK_SCHEMA = """
Return JSON with:
{
  "primary_query": "short grounding query",
  "fallback_queries": ["bounded fallback"],
  "contextual_queries": ["context preserving grounding query"],
  "local_check_questions": ["multiple-choice or direct local question with uncertain option"],
  "pair_check_questions": ["for relations only"],
  "expected_evidence_type": ["appearance", "count", "relation", "text", "shape"],
  "subject_queries": ["relation subject query if needed"],
  "object_queries": ["relation object query if needed"]
}
"""

def build_planner_step_schema(expert_names: list[str]) -> str:
    expert_name_options = "|".join(expert_names) if expert_names else "grounder|segmenter|crop_vlm|geometry|depth|text_exact"
    return f"""
Return JSON with:
{{
  "action_type": "call_expert|finalize",
  "action_intent": "initial_localization|refine_last_query|refine_regions|local_semantic_check|geometry_check|depth_check|text_check|finalize_from_evidence|budget_forced_finalize",
  "justification": "why this is the best next step",
  "expert_name": "{expert_name_options}",
  "arguments": {{
    "query_phrase": "short noun phrase for grounding-style experts only",
    "role": "target|subject|object|anchor",
    "participant_slot": "target|subject|object|anchor|anchor_1",
    "max_regions": 1,
    "region_ids": ["r1", "r2"],
    "sam_mode": "box|point|box_plus_point",
    "point_plan": {{
      "positive_points": [[0.5, 0.5]],
      "negative_points": [[0.2, 0.2]],
      "point_space": "crop_norm",
      "why_point_mode": "short reason for point refinement"
    }},
    "anchor_region_ids": ["r3"],
    "max_crops": 2,
    "view_mode": "tight|anchor_context|both",
    "context_padding": 0.15,
    "crop_query": {{
      "primitive_type": "category|abnormality|attribute|visibility|relation",
      "question": "one atomic local semantic multiple-choice question",
      "choices": ["choice_a", "choice_b", "uncertain"],
      "supporting_only": true,
      "is_compound": false,
      "requires_exact_count": false,
      "requires_exact_geometry": false,
      "requires_exact_text": false,
      "requires_global_relation": false
    }},
    "label_hint": "short noun phrase",
    "geometry_query": {{"op": "left_of", "subject_region_ids": ["r1"], "object_region_ids": ["r2"], "anchor_region_ids": [], "expected_count": null, "tolerance": 0.05, "metadata": {{}}}},
    "depth_query": {{"op": "behind", "subject_region_ids": ["r1"], "object_region_ids": ["r2"], "anchor_region_ids": [], "tolerance": 0.05, "metadata": {{}}}},
    "text_query": {{"region_ids": ["r1"], "expected_text": "hello", "allow_near_miss_reread": true}}
  }},
  "final_status": "supported|partially_supported|uncertain|contradicted",
  "confidence": 0.0,
  "rationale": "final evidence-grounded explanation",
  "evidence_summary": ["high-signal evidence item"]
}}
"""

LOCAL_VERIFICATION_SCHEMA = """
Return JSON with:
{
  "status": "supported|partially_supported|uncertain|contradicted",
  "primitive_type": "category|abnormality|attribute|visibility|relation",
  "selected_option": "one of the provided answer choices or uncertain",
  "confidence": 0.0,
  "evidence_summary": "short evidence summary for this local primitive only",
  "answer": "short answer grounded in the crop",
  "rationale": "brief evidence-first explanation"
}
"""

EVIDENCE_INTERPRETATION_SCHEMA = """
Return JSON with:
{
  "final_status": "supported|partially_supported|uncertain|contradicted",
  "confidence": 0.0,
  "rationale": "how stage2 evidence should update stage1",
  "correction_score": 0.0,
  "evidence_summary": ["high-signal evidence item"]
}
"""
