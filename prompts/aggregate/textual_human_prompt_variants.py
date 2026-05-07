from __future__ import annotations


DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT = "baseline"

TEXTUAL_HUMAN_PROMPT_VARIANT_SUFFIXES: dict[str, str] = {
    "baseline": "",
    "stage2_first": """

Experimental decision order: Stage2-first.
- First read focal/core selected targets and decide their requested reading using only Stage 2
  `final_status`, `rationale`, `evidence_summary`, and any `count_summary`.
- For a focal/core selected target, do not let Stage 1 broad positive evidence override a Stage 2
  contradiction.
- Only if a focal/core selected target is unresolved because Stage 2 is timed out, uncertain,
  partially supported, or otherwise inconclusive may you use Stage 1 as a tie-breaker.
- Do not use Stage 1 broad matches until after all focal/core selected targets have been judged.
""",
    "miss_vs_limit": """

Experimental decision order: actual miss vs verification limit.
- Before assigning any rating, classify each negative note as either:
  1. `ACTUAL_PROMPT_MISS`: evidence that a prompt-required element is wrong, missing, contradictory,
     or visibly off.
  2. `VERIFICATION_LIMIT`: crop / occlusion / resolution / still-image ambiguity / tool uncertainty
     that prevents confirmation but does not itself show the prompt is wrong.
- Only `ACTUAL_PROMPT_MISS` items may become `prompt_internal_errors`.
- `VERIFICATION_LIMIT` items must stay in `verification_uncertainties` unless the evidence positively
  supports a real miss.
- Choose the final rating from actual prompt misses, not from verification limits alone.
""",
    "decisive_gate": """

Experimental decision order: decisive-clause gate.
- First audit only decisive clauses: exact text, character corruption, symbol identity, explicit count,
  exclusivity (`only` / `none` / `all` / `empty` / `without`), comparison direction, order / sequence,
  shared-vs-separate reading, transformed identity, and decisive transformation relation.
- If any prompt-central decisive clause is contradicted, the rating cannot exceed 2, and can be 1 when
  the evidence supports an opposite or dominated-by-the-wrong-reading conclusion.
- If any prompt-central decisive clause remains unresolved, the rating cannot exceed 2.
- Only after the decisive-clause gate passes may you use softer details to choose between 4 and 3.
""",
    "contrastive_first": """

Experimental decision order: contrastive elimination.
- For each focal/core selected target that includes `contrastive_alternatives`, decide whether the
  supplied evidence better supports the requested reading or a listed contrastive alternative.
- If a contrastive alternative is better supported for a prompt-central target, treat that as an actual
  prompt miss even if the image remains broadly similar to the prompt.
- If the requested reading clearly beats the alternatives, do not downgrade only because a contrastive
  alternative remains conceivable.
- Use Stage 1 broad evidence only after the requested-vs-contrastive comparison is done.
""",
    "contrastive_then_miss_vs_limit": """

Experimental decision order: contrastive elimination, then actual miss vs verification limit.
- First, for each focal/core selected target that includes `contrastive_alternatives`, decide whether
  the supplied evidence better supports the requested reading or a listed contrastive alternative.
- If a contrastive alternative is better supported for a prompt-central target, treat that as an
  `ACTUAL_PROMPT_MISS`, not as a mere uncertainty, even if the image remains broadly similar to the prompt.
- If the requested reading clearly beats the alternatives, do not downgrade only because a contrastive
  alternative remains conceivable.
- After that requested-vs-contrastive comparison, classify every remaining negative note as either:
  1. `ACTUAL_PROMPT_MISS`: evidence that a prompt-required element is wrong, missing, contradictory,
     visibly off, or better explained by a contrastive alternative.
  2. `VERIFICATION_LIMIT`: crop / occlusion / resolution / still-image ambiguity / tool uncertainty
     that prevents confirmation but does not itself show the prompt is wrong.
- Only `ACTUAL_PROMPT_MISS` items may become `prompt_internal_errors`.
- `VERIFICATION_LIMIT` items must stay in `verification_uncertainties` unless the evidence positively
  supports a real miss.
- Choose the final rating from actual prompt misses, not from verification limits alone.
- Use Stage 1 broad evidence only after the requested-vs-contrastive comparison and miss-vs-limit
  classification are done.
""",
    "dominant_contrastive_then_miss_vs_limit": """

Experimental decision order: dominant contrastive alternative, then actual miss vs verification limit.
- First, for each focal/core selected target that includes `contrastive_alternatives`, compare the
  requested reading against the listed alternatives.
- Promote a contrastive alternative to `ACTUAL_PROMPT_MISS` only when the evidence positively supports
  that alternative and supports it more strongly than the requested reading.
- Mere plausibility, conceivability, or unresolved ambiguity is NOT enough to count as a contrastive miss.
- If the requested reading has comparable or stronger concrete support, keep the contrastive alternative
  out of `prompt_internal_errors` even if it remains conceivable.
- If both the requested reading and the contrastive alternative remain unresolved, treat that as
  `VERIFICATION_LIMIT`, not as `ACTUAL_PROMPT_MISS`.
- After that dominant-alternative check, classify every remaining negative note as either:
  1. `ACTUAL_PROMPT_MISS`: evidence that a prompt-required element is wrong, missing, contradictory,
     visibly off, or better explained by a dominant contrastive alternative.
  2. `VERIFICATION_LIMIT`: crop / occlusion / resolution / still-image ambiguity / tool uncertainty
     that prevents confirmation but does not itself show the prompt is wrong.
- Only `ACTUAL_PROMPT_MISS` items may become `prompt_internal_errors`.
- `VERIFICATION_LIMIT` items must stay in `verification_uncertainties` unless the evidence positively
  supports a real miss.
- Choose the final rating from actual prompt misses, not from verification limits alone.
- Use Stage 1 broad evidence only after the dominant-alternative check and miss-vs-limit classification
  are done.
""",
    "dominant_contrastive_then_miss_vs_limit_guardrailed": """

Experimental decision order: dominant contrastive alternative, then actual miss vs verification limit,
with rating guardrails for prompt-central exact clauses.
- First, for each focal/core selected target that includes `contrastive_alternatives`, compare the
  requested reading against the listed alternatives.
- Promote a contrastive alternative to `ACTUAL_PROMPT_MISS` only when the evidence positively supports
  that alternative and supports it more strongly than the requested reading.
- Mere plausibility, conceivability, or unresolved ambiguity is NOT enough to count as a contrastive miss.
- If the requested reading has comparable or stronger concrete support, keep the contrastive alternative
  out of `prompt_internal_errors` even if it remains conceivable.
- If both the requested reading and the contrastive alternative remain unresolved, treat that as
  `VERIFICATION_LIMIT`, not as `ACTUAL_PROMPT_MISS`.
- After that dominant-alternative check, classify every remaining negative note as either:
  1. `ACTUAL_PROMPT_MISS`: evidence that a prompt-required element is wrong, missing, contradictory,
     visibly off, or better explained by a dominant contrastive alternative.
  2. `VERIFICATION_LIMIT`: crop / occlusion / resolution / still-image ambiguity / tool uncertainty
     that prevents confirmation but does not itself show the prompt is wrong.
- Only `ACTUAL_PROMPT_MISS` items may become `prompt_internal_errors`.
- `VERIFICATION_LIMIT` items must stay in `verification_uncertainties` unless the evidence positively
  supports a real miss.
- Guardrail for prompt-central exact clauses: if an exact count / exact text / exact layout / exact
  material / exact relation clause is concretely contradicted, do NOT soften that to `SLIGHT_DEVIATION`
  merely because the broad concept is present. Usually that should stay at least `CLEAR_DEVIATION`.
- Guardrail for rating 1: reserve `MISSING_OR_OPPOSITE` for cases where the requested reading is absent,
  dominated by an opposite/normal reading, or collapses into the wrong dominant contrastive alternative.
  Do NOT use rating 1 only because one prompt-central clause is wrong when the intended overall concept is
  still visibly present; in those cases prefer `CLEAR_DEVIATION`.
- Choose the final rating from actual prompt misses, not from verification limits alone.
- Use Stage 1 broad evidence only after the dominant-alternative check, miss-vs-limit classification, and
  these rating guardrails are applied.
""",
    "dominant_contrastive_then_miss_vs_limit_no_false_missing": """

Experimental decision order: dominant contrastive alternative, then actual miss vs verification limit,
with a guardrail against false `MISSING_OR_OPPOSITE`.
- First, for each focal/core selected target that includes `contrastive_alternatives`, compare the
  requested reading against the listed alternatives.
- Promote a contrastive alternative to `ACTUAL_PROMPT_MISS` only when the evidence positively supports
  that alternative and supports it more strongly than the requested reading.
- Mere plausibility, conceivability, or unresolved ambiguity is NOT enough to count as a contrastive miss.
- If the requested reading has comparable or stronger concrete support, keep the contrastive alternative
  out of `prompt_internal_errors` even if it remains conceivable.
- If both the requested reading and the contrastive alternative remain unresolved, treat that as
  `VERIFICATION_LIMIT`, not as `ACTUAL_PROMPT_MISS`.
- After that dominant-alternative check, classify every remaining negative note as either:
  1. `ACTUAL_PROMPT_MISS`: evidence that a prompt-required element is wrong, missing, contradictory,
     visibly off, or better explained by a dominant contrastive alternative.
  2. `VERIFICATION_LIMIT`: crop / occlusion / resolution / still-image ambiguity / tool uncertainty
     that prevents confirmation but does not itself show the prompt is wrong.
- Only `ACTUAL_PROMPT_MISS` items may become `prompt_internal_errors`.
- `VERIFICATION_LIMIT` items must stay in `verification_uncertainties` unless the evidence positively
  supports a real miss.
- Guardrail for rating 1: reserve `MISSING_OR_OPPOSITE` for cases where the requested reading is absent,
  dominated by an opposite/normal reading, or collapses into the wrong dominant contrastive alternative.
  Do NOT use rating 1 only because one prompt-central clause is wrong when the intended overall concept is
  still visibly present; in those cases prefer `CLEAR_DEVIATION`.
- Choose the final rating from actual prompt misses, not from verification limits alone.
- Use Stage 1 broad evidence only after the dominant-alternative check, miss-vs-limit classification, and
  this rating-1 guardrail are applied.
""",
    "dominant_contrastive_then_miss_vs_limit_no_soften_exact": """

Experimental decision order: dominant contrastive alternative, then actual miss vs verification limit,
with a guardrail against over-softening concretely contradicted exact clauses.
- First, for each focal/core selected target that includes `contrastive_alternatives`, compare the
  requested reading against the listed alternatives.
- Promote a contrastive alternative to `ACTUAL_PROMPT_MISS` only when the evidence positively supports
  that alternative and supports it more strongly than the requested reading.
- Mere plausibility, conceivability, or unresolved ambiguity is NOT enough to count as a contrastive miss.
- If the requested reading has comparable or stronger concrete support, keep the contrastive alternative
  out of `prompt_internal_errors` even if it remains conceivable.
- If both the requested reading and the contrastive alternative remain unresolved, treat that as
  `VERIFICATION_LIMIT`, not as `ACTUAL_PROMPT_MISS`.
- After that dominant-alternative check, classify every remaining negative note as either:
  1. `ACTUAL_PROMPT_MISS`: evidence that a prompt-required element is wrong, missing, contradictory,
     visibly off, or better explained by a dominant contrastive alternative.
  2. `VERIFICATION_LIMIT`: crop / occlusion / resolution / still-image ambiguity / tool uncertainty
     that prevents confirmation but does not itself show the prompt is wrong.
- Only `ACTUAL_PROMPT_MISS` items may become `prompt_internal_errors`.
- `VERIFICATION_LIMIT` items must stay in `verification_uncertainties` unless the evidence positively
  supports a real miss.
- Guardrail for prompt-central exact clauses: if an exact count / exact text / exact layout / exact
  material / exact relation clause is concretely contradicted, do NOT soften that to `SLIGHT_DEVIATION`
  merely because the broad concept is present. Usually that should stay at least `CLEAR_DEVIATION`.
- Choose the final rating from actual prompt misses, not from verification limits alone.
- Use Stage 1 broad evidence only after the dominant-alternative check, miss-vs-limit classification, and
  this exact-clause guardrail are applied.
""",
    "dominant_contrastive_then_miss_vs_limit_missing_gate": """

Experimental decision order: dominant contrastive alternative, then actual miss vs verification limit,
with a narrow gate for rating 1.
- First, for each focal/core selected target that includes `contrastive_alternatives`, compare the
  requested reading against the listed alternatives.
- Promote a contrastive alternative to `ACTUAL_PROMPT_MISS` only when the evidence positively supports
  that alternative and supports it more strongly than the requested reading.
- Mere plausibility, conceivability, or unresolved ambiguity is NOT enough to count as a contrastive miss.
- If the requested reading has comparable or stronger concrete support, keep the contrastive alternative
  out of `prompt_internal_errors` even if it remains conceivable.
- If both the requested reading and the contrastive alternative remain unresolved, treat that as
  `VERIFICATION_LIMIT`, not as `ACTUAL_PROMPT_MISS`.
- After that dominant-alternative check, classify every remaining negative note as either:
  1. `ACTUAL_PROMPT_MISS`: evidence that a prompt-required element is wrong, missing, contradictory,
     visibly off, or better explained by a dominant contrastive alternative.
  2. `VERIFICATION_LIMIT`: crop / occlusion / resolution / still-image ambiguity / tool uncertainty
     that prevents confirmation but does not itself show the prompt is wrong.
- Only `ACTUAL_PROMPT_MISS` items may become `prompt_internal_errors`.
- `VERIFICATION_LIMIT` items must stay in `verification_uncertainties` unless the evidence positively
  supports a real miss.
- After classifying actual misses, apply a narrow rating-1 gate:
  - Use `MISSING_OR_OPPOSITE` when a focal/core decisive clause collapses the requested dominant reading,
    not merely when one local detail is wrong.
  - Typical rating-1 cases include: wrong exact text / lexical content / symbol; falsified `only` / `none`
    / `all` / `without` / `empty`; reversed comparison/order/shared-vs-separate reading; or a normal/default
    / contrastive reading that is better supported than the requested transformed identity, shape, or relation.
  - If the image still mainly expresses the requested abnormality and the miss is local, prefer
    `CLEAR_DEVIATION` over `MISSING_OR_OPPOSITE`.
- Choose the final rating from actual prompt misses, not from verification limits alone.
- Use Stage 1 broad evidence only after the dominant-alternative check, miss-vs-limit classification,
  and this narrow rating-1 gate are applied.
""",
    "dominant_contrastive_then_miss_vs_limit_missing_gate_postprocess": """

Experimental decision order: dominant contrastive alternative, then actual miss vs verification limit,
with a narrow gate for rating 1.
- First, for each focal/core selected target that includes `contrastive_alternatives`, compare the
  requested reading against the listed alternatives.
- Promote a contrastive alternative to `ACTUAL_PROMPT_MISS` only when the evidence positively supports
  that alternative and supports it more strongly than the requested reading.
- Mere plausibility, conceivability, or unresolved ambiguity is NOT enough to count as a contrastive miss.
- If the requested reading has comparable or stronger concrete support, keep the contrastive alternative
  out of `prompt_internal_errors` even if it remains conceivable.
- If both the requested reading and the contrastive alternative remain unresolved, treat that as
  `VERIFICATION_LIMIT`, not as `ACTUAL_PROMPT_MISS`.
- After that dominant-alternative check, classify every remaining negative note as either:
  1. `ACTUAL_PROMPT_MISS`: evidence that a prompt-required element is wrong, missing, contradictory,
     visibly off, or better explained by a dominant contrastive alternative.
  2. `VERIFICATION_LIMIT`: crop / occlusion / resolution / still-image ambiguity / tool uncertainty
     that prevents confirmation but does not itself show the prompt is wrong.
- Only `ACTUAL_PROMPT_MISS` items may become `prompt_internal_errors`.
- `VERIFICATION_LIMIT` items must stay in `verification_uncertainties` unless the evidence positively
  supports a real miss.
- After classifying actual misses, apply a narrow rating-1 gate:
  - Use `MISSING_OR_OPPOSITE` when a focal/core decisive clause collapses the requested dominant reading,
    not merely when one local detail is wrong.
  - Typical rating-1 cases include: wrong exact text / lexical content / symbol; falsified `only` / `none`
    / `all` / `without` / `empty`; reversed comparison/order/shared-vs-separate reading; or a normal/default
    / contrastive reading that is better supported than the requested transformed identity, shape, or relation.
  - If the image still mainly expresses the requested abnormality and the miss is local, prefer
    `CLEAR_DEVIATION` over `MISSING_OR_OPPOSITE`.
- Choose the final rating from actual prompt misses, not from verification limits alone.
- Use Stage 1 broad evidence only after the dominant-alternative check, miss-vs-limit classification,
  and this narrow rating-1 gate are applied.
""",
    "errors_then_rating": """

Experimental decision order: errors first, rating second.
- Do not choose the final rating first.
- First draft `prompt_internal_errors`, `prompt_external_errors`, and `verification_uncertainties`.
- Then derive the rating from that drafted error list:
  - no prompt-internal errors -> usually 4 unless a meaningful visible miss clearly warrants 3
  - only `SLIGHT` prompt-internal errors -> 3
  - any `CLEAR` prompt-internal error -> 2 or 1
  - any `FATAL` prompt-internal error or opposite dominant reading -> 1
- Keep the rationale aligned with the drafted error list rather than softening the rating afterward.
""",
}

TEXTUAL_HUMAN_PROMPT_VARIANTS: tuple[str, ...] = tuple(TEXTUAL_HUMAN_PROMPT_VARIANT_SUFFIXES.keys())


def normalize_textual_human_prompt_variant(value: str | None) -> str:
    variant = str(value or "").strip().lower().replace("-", "_")
    if not variant:
        return DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT
    if variant not in TEXTUAL_HUMAN_PROMPT_VARIANT_SUFFIXES:
        supported = ", ".join(TEXTUAL_HUMAN_PROMPT_VARIANTS)
        raise ValueError(f"Unsupported textual human prompt variant: {value!r}. Supported: {supported}")
    return variant


def build_textual_human_prompt_suffix(variant: str | None) -> str:
    return TEXTUAL_HUMAN_PROMPT_VARIANT_SUFFIXES[normalize_textual_human_prompt_variant(variant)]
