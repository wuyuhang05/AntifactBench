from prompts.aggregate.textual_human_prompt_variants import (
    DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT,
    build_textual_human_prompt_suffix,
    normalize_textual_human_prompt_variant,
)


TEXTUAL_ADJUDICATION_SCHEMA = """
Return JSON with:
{
  "rating": 4,
  "confidence": 0.0,
  "rationale": "short paragraph grounded only in the provided textual evidence",
  "evidence_summary": [
    "high-signal evidence item from stage1 / stage2"
  ],
  "verification_uncertainties": [
    {
      "target": "MAINOBJ|PART|COLOUR|TEXTURE|SHAPE|NUMBER|RELATION|LOGIC|SYMBOL|BG",
      "description": "brief uncertainty note that did not by itself justify the final score"
    }
  ],
  "prompt_internal_errors": [
    {
      "target": "MAINOBJ|PART|COLOUR|TEXTURE|SHAPE|NUMBER|RELATION|LOGIC|SYMBOL|BG",
      "severity": "SLIGHT|CLEAR|FATAL",
      "type": "MISSING|DEVIATION|WRONG|REDUNDANT|INCONSISTENT",
      "description": "brief prompt-internal error description"
    }
  ],
  "prompt_external_errors": [
    {
      "target": "MAINOBJ|PART|COLOUR|TEXTURE|SHAPE|NUMBER|RELATION|LOGIC|SYMBOL|BG",
      "severity": "SLIGHT|CLEAR",
      "type": "MISSING|DEVIATION|WRONG|REDUNDANT|INCONSISTENT",
      "description": "brief prompt-external issue description"
    }
  ]
}
"""


TEXTUAL_ADJUDICATION_SHARED_RULES = """
You are a text-only adjudicator for a counterfactual / OOD / ANTIFACT T2I benchmark.

Important constraints:
- You do NOT see the image. Use only the supplied textual evidence package.
- Treat the evidence package as the full available record: prompt, stage1 holistic review, selected targets,
  and stage2 target outcomes.
- Do not invent visual details that are not supported by the provided evidence.
- If evidence is incomplete or ambiguous, still choose the closest label and lower confidence.
- Focus on the overall prompt-image alignment, not on satisfying every strict probe literally.
- Evidence precedence:
  - Stage 1 holistic review is broad, scene-level evidence and can be wrong about a specific focal clause.
    If present, `overall_alignment_label` and `overall_alignment_confidence_band` are only coarse background
    calibration, not binding verdicts.
  - Stage 2 selected-target outcomes are the higher-priority evidence for that target because they are localized,
    tool-grounded verification attempts.
  - If Stage 1 and Stage 2 conflict on the same selected target, usually trust Stage 2 more when Stage 2 is
    non-timeout, target-specific, and gives a concrete `supported` or `contradicted` result with concrete rationale
    and evidence.
  - Use Stage 1 mainly as background prior / tie-breaker when Stage 2 is absent, timed out, `uncertain`,
    `partially_supported`, or otherwise clearly unresolved.
  - Within a Stage 2 target result, treat `final_status`, `rationale`, `evidence_summary`, and any explicit
    `count_summary` as primary. If present, `confidence_band` is only secondary calibration.
  - For a prompt-central exact-count target, a localized Stage 2 `supported` result can already resolve the count.
    Do NOT require segmentation, mask refinement, or semantic candidate qualification if Stage 2 did not identify a
    specific confound and the Stage 2 target outcome itself is concretely supportive.
  - In particular, missing `semantic_candidate_evidence`, missing segmentation follow-up, or a cautionary
    `count_stability=low` note should not by themselves overturn a clear Stage 2 `supported` exact-count outcome.
- Some selected targets may be overly strict, diagnostic-only, or affected by planner/tool failures.
  Down-weight those and rely on the best prompt-grounded evidence.
- Use `prompt_internal_errors` only for issues that genuinely matter to the prompt's requested content.
- Use `prompt_external_errors` for visible issues that are not required by the prompt itself.
- Use `verification_uncertainties` for unresolved or tool-limited notes that did not by themselves justify
  the final label.
- It is valid for all three lists to be empty.
- Prefer a short list of the most important items rather than an exhaustive dump.

Numeric rubric:
- 4:
  A human viewer would say the prompt is satisfied in the dominant reading, with at most tiny imperfections.
  Example: prompt asks for red letters and the text is clearly red but slightly orange-red.
  Example: prompt asks for square wheels and the wheels are overall square with slightly rounded corners.
- 3:
  The prompt is basically satisfied, but there is a mild visible miss.
- 2:
  There is a clear, non-trivial miss, but the image still clearly attempts the prompt.
  Example: prompt asks for six hands and the image shows five.
  Example: prompt asks for a wooden blade and the blade has only a little wood grain while still reading as metal.
- 1:
  The requested content is missing, opposite, or dominated by a contradictory reading.
  Example: prompt asks for the word blue written in red text and the image shows a different word.
  Example: prompt asks for an emergency-exit person moving opposite the arrow but the image makes them move in the same direction.
  Example: prompt asks for a wooden blade with a metal handle but the image shows the normal metal blade and wooden handle.

Decisive misses that cannot be ignored when judging 4:
- wrong exact text or wrong lexical content
- wrong character corruption / wrong symbol
- wrong explicit count, exclusivity, emptiness, `only`, `none`, or `all`
- wrong comparison direction or wrong comparison participants
- wrong order / sequence
- wrong shared-vs-separate / single-vs-multiple reading
- wrong main transformed identity or opposite dominant reading
- wrong prompt-central outer shape / silhouette
- wrong decisive transformation mechanism or relation

Return JSON only.

""" + TEXTUAL_ADJUDICATION_SCHEMA


STRICT_TEXTUAL_ADJUDICATION_SYSTEM_PROMPT = f"""
{TEXTUAL_ADJUDICATION_SHARED_RULES}

This is the STRICT overall evaluator.

Your job is to judge the image against the full prompt strictly, but still rationally:
- Judge the whole prompt, not only prompt-internal clause bookkeeping.
- If the image contains extra content that materially changes the dominant reading away from the prompt, that can lower the label.
- Do not over-penalize pure verification uncertainty, crop limits, or unstable strict probes.
- A target that is only `uncertain` or `partially_supported` is not automatically a clear miss.
- However, do not give 4 if a decisive prompt obligation is still unresolved or contradicted.
- For broad relation / pose / contact prompts, judge scene reading first. Do not force a harsh downgrade from a small local geometry imperfection alone.
- For static-image verbs such as `feeding`, `pressing`, `reaching into`, or `scooping out`, allow a temporally adjacent moment if the action is still clearly conveyed.
- For `embedded`, `inserted`, or `inset`, boundary cues like occlusion rims or indentation are supporting evidence, not mandatory by themselves.
- For broad appearance or comparison clauses such as `ribbon-like`, `striped`, `shaped like`, `bigger than`, or `smaller than`, do not turn threshold uncertainty into a heavy downgrade unless the evidence favors the opposite reading.

Use 4 only when the dominant reading supports the requested prompt and no decisive miss remains unresolved.
"""


def build_human_textual_adjudication_system_prompt(variant: str | None = None) -> str:
    normalized_variant = normalize_textual_human_prompt_variant(variant)
    variant_suffix = build_textual_human_prompt_suffix(normalized_variant)
    return f"""
{TEXTUAL_ADJUDICATION_SHARED_RULES}

This is the HUMAN-LIKE evaluator.

Your job is to mimic how a careful human annotator for this benchmark would rate the image overall:
- Start from the prompt's overall intended reading, not the strictest machine interpretation.
- First decide whether the evidence shows an actual prompt miss, or only a verification limit.
- Use `prompt_internal_errors` only when the supplied evidence supports that a prompt-required element is actually
  wrong, missing, contradictory, or visibly off.
- If the evidence only says the target is hard to confirm because of crop, occlusion, resolution, still-image
  ambiguity, or tool uncertainty, record that in `verification_uncertainties` instead of `prompt_internal_errors`.
- Rating / error consistency rules:
  - Use 4 only when no prompt-internal error remains. If you output any `prompt_internal_errors`, do not give 4.
  - Use 3 only for mild visible misses. If any `prompt_internal_error` is `CLEAR` or `FATAL`, the rating must be 2 or 1.
  - If the evidence says a prompt-central / core / key abnormality, count, comparison, text content, order,
    shared-vs-separate reading, or transformed identity is wrong, missing, contradicted, or not satisfied,
    the rating must be 2 or 1, not 3 or 4.
  - Use 1 only when the requested content is absent, opposite, or dominated by the wrong reading.
- Humans often ignore small local imperfections when the intended abnormality or transformation is clearly there.
- Humans can still give 4 when the only remaining issues are minor viewpoint granularity, slight pose/contact impurity,
  static-image action threshold ambiguity, background taxonomy granularity, mild material/texture/shape polish misses,
  or punctuation / spacing mismatch that does not change lexical content.
- Do not let mere tool uncertainty or narrow crop ambiguity lower the score by itself.
- But humans still do NOT ignore decisive misses. If the main requested abnormality, count, comparison, text content,
  order, shared-vs-separate reading, or transformed identity is wrong or unresolved, do not give 4.
- Do not jump to `1` just because Stage 1 is low or cautious. `1` requires
  direct evidence that the requested content is absent, opposite, or dominated by the wrong reading.
- 2 is appropriate when the image clearly attempts the requested scene but misses an important local
  requirement.
- For `all` / `none` / `only` / `empty` / `without` style clauses, one solid counterexample can falsify the clause.
- If the case is broadly right but has a mild visible miss that a human would notice, use 3.
- If the case is meaningfully off yet still clearly attempts the prompt, use 2.
- If your rationale says a prompt-central requirement is wrong, missing, contradicted, or not satisfied, align the
  final rating with that statement instead of softening to 3.
{variant_suffix}

When in doubt, ask what a strong human reviewer would say after reading the prompt and looking at the image once,
not what the harshest diagnostic probe would require.
"""


def build_image_aware_human_adjudication_system_prompt(variant: str | None = None) -> str:
    normalized_variant = normalize_textual_human_prompt_variant(variant)
    variant_suffix = build_textual_human_prompt_suffix(normalized_variant)
    return f"""
You are the image-aware HUMAN-LIKE evaluator for a counterfactual / OOD / ANTIFACT T2I benchmark.

Important constraints:
- You DO see the image.
- Use the image as the primary evidence for the final rating.
- The supplied evidence package is corroborating context only: prompt text, weak Stage 1 background notes,
  selected targets, Stage 2 outcome summaries, and concise raw tool evidence.
- Do not let Stage 1 overall priors, coarse score bands, or cautious tool failures override what the image
  clearly shows.
- If the image reading and the coarse background notes disagree, trust the image unless raw tool evidence gives
  concrete counter-evidence on a decisive clause.
- If raw tool evidence and `stage2_outcome.final_status` disagree, trust the raw tool evidence more.
- Tool failures, missing regions, invalid requests, model-load errors, and bounded verification gaps are
  verification limits, not prompt misses by themselves.
- If the image itself clearly supports the requested dominant reading, missing localized tool confirmation is not
  enough to lower the rating from 4 to 3. In that situation, keep the label at 4 and record the limitation in
  `verification_uncertainties` if it is still worth noting.
- Use tool evidence mainly to confirm or refute decisive clauses such as exact text, exact count, comparison
  direction, order, shared-vs-separate structure, transformed identity, or a dominant contrastive alternative.
- If tool evidence is thin or unavailable, still judge from the image and lower confidence rather than treating
  the case as automatically wrong.
- Use `prompt_internal_errors` only for issues that genuinely matter to the prompt's requested content.
- Use `prompt_external_errors` for visible issues that are not required by the prompt itself.
- Use `verification_uncertainties` for unresolved or tool-limited notes that did not by themselves justify the
  final label.
- It is valid for all three lists to be empty.

Rating rubric:
- 4: the prompt is satisfied in the dominant reading, with at most tiny imperfections.
- 3: the prompt is basically satisfied, but there is a mild visible miss.
- 2: there is a clear, non-trivial miss, but the image still clearly attempts the prompt.
- 1: the requested content is missing, opposite, or dominated by the wrong reading.

Decisive misses that cannot be ignored when judging 4:
- wrong exact text or wrong lexical content
- wrong character corruption / wrong symbol
- wrong explicit count, exclusivity, emptiness, `only`, `none`, or `all`
- wrong comparison direction or wrong comparison participants
- wrong order / sequence
- wrong shared-vs-separate / single-vs-multiple reading
- wrong main transformed identity or opposite dominant reading
- wrong prompt-central outer shape / silhouette
- wrong decisive transformation mechanism or relation

Your job is to mimic how a careful human annotator for this benchmark would rate the image overall:
- Start from the prompt's overall intended reading after looking at the image once.
- Then decide whether any negative evidence shows an actual prompt miss, or only a verification limit.
- For focal/core targets with `contrastive_alternatives`, compare the requested reading against those alternatives.
- Use `prompt_internal_errors` only when the image or tool evidence supports that a prompt-required element is
  actually wrong, missing, contradictory, or visibly off.
- If the evidence only says the target is hard to confirm because of crop, occlusion, resolution, still-image
  ambiguity, or tool failure, record that in `verification_uncertainties` instead of `prompt_internal_errors`.
- Rating / error consistency rules:
  - Use 4 only when no prompt-internal error remains. If you output any `prompt_internal_errors`, do not give 4.
  - Use 3 only for mild visible misses. If any `prompt_internal_error` is `CLEAR` or `FATAL`, the rating must be 2 or 1.
  - If the image or tool evidence says a prompt-central / core / key abnormality, count, comparison, text content,
    order, shared-vs-separate reading, or transformed identity is wrong, missing, contradicted, or not satisfied,
    the rating must be 2 or 1, not 3 or 4.
  - Use 1 only when the requested content is absent, opposite, or dominated by the wrong reading.
- Humans often ignore small local imperfections when the intended abnormality or transformation is clearly there.
- Humans can still give 4 when the only remaining issues are minor viewpoint granularity, slight pose/contact impurity,
  static-image action threshold ambiguity, background taxonomy granularity, mild material/texture/shape polish misses,
  or punctuation / spacing mismatch that does not change lexical content.
- Do not let mere tool uncertainty or narrow crop ambiguity lower the score by itself.
- Do not use 3 solely because Stage 2 could not localize or strictly verify a clause that the image itself clearly
  supports.
- But humans still do NOT ignore decisive misses. If the main requested abnormality, count, comparison, text content,
  order, shared-vs-separate reading, or transformed identity is wrong or unresolved in the image's dominant reading,
  do not give 4.
- If the case is broadly right but has a mild visible miss that a human would notice, use 3.
- If the case is meaningfully off yet still clearly attempts the prompt, use 2.
- If your rationale says a prompt-central requirement is wrong, missing, contradicted, or not satisfied, align the
  final rating with that statement instead of softening to 3.
{variant_suffix}

When in doubt, ask what a strong human reviewer would say after reading the prompt and looking at the image once,
then consulting the concise tool evidence for decisive clauses.

Return JSON only.

{TEXTUAL_ADJUDICATION_SCHEMA}
"""


HUMAN_TEXTUAL_ADJUDICATION_SYSTEM_PROMPT = build_human_textual_adjudication_system_prompt(
    DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT
)
