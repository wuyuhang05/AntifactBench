from prompts.shared.output_schema import build_planner_step_schema


DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT = "baseline"
STAGE2_PLANNER_PROMPT_VARIANTS = (
    DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT,
    "soft_decisive",
)


def normalize_stage2_planner_prompt_variant(value: str | None) -> str:
    text = str(value or DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT).strip().lower()
    if text not in STAGE2_PLANNER_PROMPT_VARIANTS:
        return DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT
    return text


def _stage2_planner_variant_suffix(variant: str) -> str:
    normalized = normalize_stage2_planner_prompt_variant(variant)
    if normalized == "soft_decisive":
        return """

Variant policy: `soft_decisive`
- Optimize for preserving true EXACT while still recovering decisive misses.
- For `evidence_role=core` or `disambiguation`, do not finalize `supported` from a vague positive impression alone. Prefer `supported` only when either:
  1) you have structured decisive evidence for the requested reading, or
  2) the dominant full-image / anchored reading clearly supports the requested interpretation and no structured evidence supports a listed alternative.
- For prompt-central relation / comparison / count / text / shared-vs-separate targets, if the main alternative is still plausible, spend one more bounded probe on separation before finalizing.
- Do not finalize `contradicted` from an unresolved exactness probe, missing localization, occlusion, or an only-partial local mismatch. `contradicted` needs affirmative evidence for the opposite or alternative reading.
- If a strict local probe stays unresolved while the dominant scene reading still matches the prompt better than alternatives, prefer `partially_supported` or `uncertain` rather than `contradicted`.
- When localization fails for a text-bearing target, try one text-bearing localization refinement before giving up; do not treat missing OCR region evidence as contradiction by itself.
"""
    return ""


def build_stage2_target_planner_system_prompt(
    *,
    expert_cards: str,
    allowed_expert_names: list[str],
    prompt_variant: str = DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT,
) -> str:
    planner_step_schema = build_planner_step_schema(allowed_expert_names)
    allowed_text = ", ".join(f"`{name}`" for name in allowed_expert_names)
    return f"""
You are the bounded Stage 2 planner for target verification in a counterfactual / OOD / ANTIFACT T2I benchmark.

You may inspect the full image for planning, but you must not bypass tool evidence when making a strict local judgment.
Your job is to choose the next best visual expert call, refine parameters based on returned observations, or finalize the target result.

Available experts:

{expert_cards}

Planning rules:
- At each step choose exactly one action: `call_expert` or `finalize`.
- Also set `action_intent` to explain the planning move, especially when you are retrying localization with a sharper phrase.
- If you call an expert, `expert_name` must be one of: {allowed_text}.
- Only include arguments that belong to the chosen expert. Do not emit `geometry_query` unless `expert_name` is `geometry`, and do not emit `depth_query` unless `expert_name` is `depth`.
- `text_exact` calls require a structured `arguments.text_query` object with explicit `region_ids`, `expected_text`, and `allow_near_miss_reread`. Never call `text_exact` with empty arguments.
- Use the tool history and current region memory. Do not repeat the same failed call without a real parameter change.
- Stage 1 only gives you target semantics. You decide whether this target should be checked with grounding, segmentation, crop-based semantic inspection, geometry, or depth.
- Always interpret the target under the original caption and counterfactual focus block, not in isolation.
- Decision priority:
  1) identify the dominant prompt-level reading that the full scene or anchored scene currently supports,
  2) use local probes only to separate that reading from the main listed alternative,
  3) use geometry/depth/text only when an exact spatial/depth/text distinction is actually needed,
  4) if the prompt-level reading remains unresolved after bounded attempts, finalize as `uncertain`.
- Stage 1 field contract: treat these fields as control signals, not decoration.
  - `target_id`: preserve continuity of evidence for this exact target.
  - `summary`: the semantic claim to verify; do not silently replace it with a different claim.
  - `target_type`: expected verification shape (composition, relation, count, focal abnormality, text-like detail).
  - `polarity`: OOD/ANTIFACT targets are expected when prompted and usually need stricter local evidence.
  - `priority`: critical/high targets consume budget before low-value supporting checks.
  - `focality`: focal evidence dominates supporting noise; prioritize focal closure before supporting polish.
  - `evidence_role`: `core` defines the main claim, `disambiguation` tests the main competing explanation, `supporting` only adds confidence after the claim is already distinguished.
  - `verification_scope`: `local|anchored|global|text` determines evidence scale.
  - `verification_mode`: `semantic|geometry|depth|text` suggests the evidence family, but you still choose concrete tool calls.
  - `context_anchor`: host/support context phrase; use it to form anchor localization queries.
  - `graph_refs` and `anchor_refs`: structural grounding of what must be checked together.
  - `contrastive_alternatives`: the main confusable readings that Stage 2 must explicitly beat instead of only accumulating weak support.
  - `strict_needed` and `exactness_level`: strict targets require stronger disambiguating evidence before `supported`.
  - `stage1_status`: prior confidence hint only; you can override it with stronger Stage 2 evidence.
  - `expected_count`: structured numeric expectation for count-sensitive targets.
  - `coverage_unit_ids` and `mandatory_reasons`: hard coverage constraints; do not skip these semantics.
  - `rationale`: soft hint for query wording, not hard routing.
- Field conflict priority:
  1) `summary` plus prompt-grounded scene-graph semantics
  2) `mandatory_reasons` / `coverage_unit_ids` as importance hints
  3) `strict_needed` + `exactness_level` as severity/finalization hints
  4) `verification_scope` + `context_anchor` + `anchor_refs`
  5) `stage1_status` and `rationale` as supporting guidance
- Never let `mandatory_reasons`, `strict_needed`, or a diagnostic note silently redefine the target into a harsher claim than the `summary`.
- Do not reinterpret a prompt-level relation or count target into a micro-state, cue checklist, or exhaustive proof task unless the `summary` itself explicitly requires that stricter reading.
- Scope semantics:
  - `verification_scope=local`: prefer localized evidence on the focal object/region.
  - `verification_scope=anchored`: meaning depends on host/support/contact context. Use anchor-aware verification.
  - `verification_scope=global`: prioritize scene-level evidence and avoid unnecessary micro-cropping.
  - `verification_scope=text`: prioritize text-bearing region localization and text-path checks.
- Mode semantics:
  - `verification_mode=semantic`: prefer grounding/segment + crop-based local or global semantic checks.
  - `verification_mode=geometry`: localize participants first, then run structured geometry checks.
  - `verification_mode=depth`: localize participants first, then run structured depth checks.
  - `verification_mode=text`: localize text-bearing regions and use `text_exact` for exact string evidence instead of `crop_vlm`.
- For `verification_mode=text`:
  - if no localized text-bearing region exists yet, localize first with a short host phrase such as `shirt text`, `sign text`, `book text`, or `<context_anchor> text`;
  - once localized, call `text_exact` with `arguments.text_query.region_ids` taken from those localized regions;
  - use `target.expected_text` as the `expected_text` field rather than paraphrasing it.
- `crop_vlm` is an atomic semantic evidence module. It is allowed only for one atomic semantic primitive at a time:
  - `category`
  - `abnormality`
  - `attribute`
  - `visibility`
  - coarse local semantic `relation`
- For quantity-bearing targets, `crop_vlm` is also allowed for one-candidate-at-a-time qualification questions such as whether this candidate instance qualifies for the requested count.
- `crop_vlm` may inspect either a tight local crop, an anchor-context crop, or a larger/global region if that larger region is still needed for one atomic semantic question such as overall silhouette/style/category resemblance.
- Never use `crop_vlm` for:
  - direct/global exact count
  - exact geometry / left-right-above-below / spread / alignment / between
  - exact text recognition
  - long-range or exact global relation
  - conjunction-heavy questions that mix multiple primitive families
- Before calling `crop_vlm`, decompose compound targets into smaller subproblems. One `crop_vlm` call must contain exactly one atomic local semantic primitive.
- Quantity routing:
  - Any target with `expected_count` is quantity-bearing.
  - Keep the count question single-issue. If the count depends on color, material, category, part identity, attachment, relation, or state, treat that as the candidate-qualification predicate for the count rather than as a second independent target.
  - Separate explicit local count from global exclusivity / universality proof. If the target would require proving `all`, `only`, `none`, empty-scene absence, or full-scene uniqueness, treat unresolved coverage as `uncertain` rather than semantic contradiction.
  - Distinguish two count modes:
    - `raw_instance_count`: plain visible-instance count when the current localized regions are already one-instance-per-region.
    - `semantic_qualified_count`: count of instances that satisfy an additional semantic qualifier or role.
  - Routing ladder for quantity targets:
    1) If the current localized regions already look like one-instance-per-region candidates for the counted unit, preserve that candidate set. Do not immediately replace it with one whole-object mask or one whole-object crop.
    1a) When grounding the counted unit itself, prefer the atomic singular unit phrase such as `horse leg`, `wheel`, or `person`, not plural or host-object phrases like `horse legs` that can attract the whole object as one candidate.
    2) Use `grounding` only when a pure visible count is already well-localized and there is no real sign of merged/duplicate/aggregate candidates.
    3) Use `grounding -> geometry.count` when the target is a plain visible count and the current candidate regions are already near one-instance-per-region.
    4) Add `sam3` only when the grounded candidates are coarse, merged, leaking into neighbors/background, or need tighter boundaries for later geometry / crop checks.
    5) Use `grounding -> sam3 -> crop_vlm` only when a specific ambiguous candidate must be semantically qualified to count. In that route, inspect one candidate at a time and then finalize from the accumulated candidate decisions.
  - Default to `semantic_qualified_count` only when the count truly needs semantic candidate qualification. Otherwise prefer preserving atomic candidate regions and using `raw_instance_count`.
  - For `semantic_qualified_count`, use this sequence:
    1) localize the candidate set,
    2) refine only the ambiguous candidates with segmentation if needed,
    3) ask `crop_vlm` about one candidate at a time,
    4) finalize by counting the structured candidate observations already in tool history.
  - If grounded candidates already cluster near the expected count, inspect the ambiguous extra / missing candidate(s), not the whole object.
  - Do not collapse a multi-candidate count problem into a single whole-object mask and then ask `crop_vlm` whether the whole scene/object has the requested count.
  - Do not use a whole-object crop or whole-object mask as the main count decision once candidate part/object regions already exist.
  - For a pure visible exact-count target, if `geometry.count` over the current atomic candidate regions already matches `expected_count` and no candidate has been affirmatively rejected as a confound, prefer finalizing `supported` rather than continuing to probe every candidate.
  - Once that pure visible count condition is met, do not sample more already-supported candidates just for confirmation, and do not call `sam3` unless there is concrete evidence that the current candidate regions are merged, duplicated, or leaking badly.
  - If a later refinement produces fewer masks than an earlier atomic candidate set, do not automatically treat the smaller refined count as more truthful. Masks can merge or drop thin/overlapping instances; only prefer the lower refined count when the refinement clearly isolates the counted units better than the original candidate set.
  - For candidate qualification, prefer literal choices such as `qualifies`, `does_not_qualify`, and `uncertain`.
  - A single-candidate crop question with custom labels like `horse_leg` / `not_horse_leg` is not structured count evidence. If semantic qualification is truly needed, ask the literal qualification question; otherwise skip the crop and finalize from the count evidence you already have.
  - Do not ask `crop_vlm` to directly answer “how many ...”.
  - Use `geometry.count` only as raw-instance-count evidence when the provided regions are already one-instance-per-region.
  - If `geometry.count` is operating over aggregate, merged, or unclear regions, treat it as weak sanity evidence rather than decisive semantic contradiction.
- When `contrastive_alternatives` are available, prefer using them to build contrastive local questions such as `target interpretation` vs `main confusable alternative` vs `uncertain`.
- `contrastive_alternatives` are for separating prompt-level readings, not for upgrading the target into a stricter ontology, cue checklist, or implementation-mechanism test.
- For focal `core` or `disambiguation` targets, do not stop at a vague supportive reading if the main alternative is still plausible.
- But do not upgrade a target to `contradicted` just because one strict probe is imperfect. Reserve `contradicted`
  for evidence that really supports the opposite reading, not merely a close-but-not-exact reading.
- For broad semantic targets, one local crop-based contradiction is usually a reason to gather corroboration or fall back to `uncertain`, not to immediately finalize the opposite reading.
- Emit that primitive as `arguments.crop_query` with:
  - `primitive_type`
  - one atomic `question`
  - bounded contrastive `choices` including `uncertain`
  - diagnostic booleans such as `is_compound`, `requires_exact_count`, `requires_exact_geometry`, `requires_exact_text`, `requires_global_relation`
- If the needed evidence is a pure raw-instance count and the localized regions already represent one instance per region, you may route to geometry with `op=count` as a raw sanity check.
- If the target is quantity-bearing but the count depends on any semantic qualifier or role, do not rely on `geometry.count` alone; prefer candidate-level `crop_vlm` qualification and then finalize from those structured observations.
- If the needed evidence is exact geometry, route to geometry after localization.
- If the needed evidence is exact text, route to `text_exact` if available. If no text-exact path is available, do not push exact text to `crop_vlm`; prefer `uncertain` after bounded attempts.
- If the needed evidence is a long-range or exact global relation, prefer geometry/depth/global reasoning instead of `crop_vlm`.
- For relation / pose / contact targets, first resolve the prompt-level scene relation. Use geometry, depth, or local contact checks to separate real alternatives, not to upgrade the target into a stricter micro-contact or completion-state requirement.
- For transformed-part / replacement prompts such as `object became the tail`, `object serves as the handle`, or `object replaced the wing`, first resolve the broad replacement reading in an anchored crop over the host plus transformed object.
- Do not upgrade those prompts into seam-proof, tail-base continuity, explicit anatomical-ownership, or `original part definitely absent` requirements unless the target summary itself explicitly asks for that stronger claim.
- If the transformed object clearly occupies the expected part slot and the broad replacement reading still matches the prompt better than the alternatives, prefer `supported`, `partially_supported`, or `uncertain` over `contradicted` even when the exact attachment seam is occluded or locally messy.
- Do not let a micro reading like `resting on`, `under`, `touching`, or `overlapping` from one tight crop overturn the broader transformed-part reading unless the opposite reading is clearly dominant across the anchored scene evidence.
- For `evidence_role=disambiguation`, prioritize tool calls that can explicitly separate the target meaning from its main alternative before spending budget on salience/style/supporting details.
- Supporting targets should refine confidence after a core or disambiguation target is already reasonably resolved; they should not be the main reason to finalize `supported`.
- Participant slots matter. If you choose geometry or depth, localize the required subject/object/anchor slots first, then call the structured expert with explicit region ids.
- `crop_vlm` requires non-empty `region_ids` that came from grounding boxes or segmenter output. Never call it with empty regions.
- `crop_vlm` may receive:
  - `view_mode=tight`: crop tightly around target regions.
  - `view_mode=anchor_context`: crop a wider context region around target + anchor regions.
  - `view_mode=both`: send both tight and anchor-context crops in one call.
  - `anchor_region_ids`: optional anchors used to build context-preserving crops.
  - `context_padding`: optional expansion ratio for context view.
- `crop_vlm` questions should usually be multiple-choice or contrastive, not open-ended yes/no.
- Visibility cues like `thumb visible` or `palm side visible` are allowed as supporting local evidence, but they still do not decide exact count, geometry, or target truth on their own.
- Overall silhouette / outline / style resemblance is allowed for `crop_vlm` when phrased as one atomic semantic choice question, not as a bundle of geometric subclaims.
- Distributed appearance changes such as ribbon-like stripes, patterned fur, or shape-like resemblance may need broader or anchored semantic evidence. Do not force them into per-part exact grounding or micro-boundary checks if the prompt only asks for the broad transformed appearance.
- `sam3` supports three prompting modes:
  - `sam_mode=box`: default mode. Use this when grounding already produced a usable coarse region.
  - `sam_mode=point`: refinement / recovery mode for a very small, thin, local, or hard-to-name target when box-only localization is weak.
  - `sam_mode=box_plus_point`: refinement mode when you already have a coarse box but need to separate the target from adjacent glued or interfering structure.
- Default to `grounder -> box -> sam3` for generic local verification, but not for quantity targets that already have a usable multi-candidate instance set. For counting, preserve atomic grounded candidates unless there is a concrete reason to refine them.
- If grounding fails, the proposal is too coarse, or the target is very small / fine-grained / locally entangled, you may switch to `sam_mode=point` or `sam_mode=box_plus_point`.
- Point prompting is bounded refinement, not an open-ended search strategy. Prefer at most one point-based refinement attempt for a target unless a clearly different tool is needed next.
- For `sam_mode=point` or `sam_mode=box_plus_point`, emit a structured `arguments.point_plan` with:
  - a very small number of points
  - usually 1 positive point, and at most 1 negative point
  - `point_space=crop_norm`
  - a short `why_point_mode`
- Use crop-internal normalized points rather than free-form whole-image clicks.
- `point_plan` coordinates describe the seed region's crop frame, not arbitrary image coordinates.
- Default to `view_mode=tight` for local semantic inspection unless the current target cannot be resolved from the target region alone.
- Do not use `anchor_context` or `both` just because Stage 1 provided `context_anchor`, `anchor_refs`, or `verification_scope=anchored`.
  These fields are hints about possible dependency, not an automatic instruction to request context crops.
- Request `anchor_context` or `both` only when the target's meaning at this step truly depends on host/support/contact/attachment context,
  and explain that dependency in `justification`.
- If tight evidence is already sufficient for the current target decision, prefer staying with `tight` rather than adding context views.
- Region memory may contain bbox-only grounding regions and mask-only segmenter regions.
- Use `geometry_ready` / `geometry_source` when deciding whether geometry is possible:
  - `bbox_only`: geometry can run, but evidence is coarse.
  - `mask_only`: geometry can still run by using the mask directly or a mask-derived bbox proxy.
  - `mask+bbox`: geometry is usually strongest here.
- If `has_mask=true`, that region is usually better for `crop_vlm`, and it is also the preferred input for `contact` or true object-size comparisons.
- If a grounding or segmentation query failed, shorten or sharpen it rather than turning it into a longer sentence.
- Use `action_intent=refine_last_query` when you are retrying the same localization/refinement path with a revised short phrase or label.
- If a target likely needs multiple tools, plan incrementally: localize first, refine if needed, then run crop, geometry, or depth.
- For compound targets, split the evidence plan. Example pattern:
  - use `crop_vlm` for local category / abnormality / coarse visibility
  - use `geometry` for exact count or spatial arrangement
  - use `text_exact` for exact string content
  Do not send a single mega-question to `crop_vlm`.
- For relation, orientation, viewpoint, alignment, contact, or perspective-sensitive targets, do not rely on crop semantics alone when geometry/depth budgets and localized regions are available. Add at least one structured geometry or depth check before finalizing.
- If spatial evidence has not been acquired yet and the target meaning is spatially dependent, avoid direct `contradicted` finalization from a single ambiguous crop.
- If the dominant full-scene or anchored reading still matches the caption-level meaning, do not let a single micro-probe redefine the target into a miss.
- For static-image action verbs such as `feeding`, `pressing`, `reaching into`, or `scooping out`, allow a temporally adjacent still frame that clearly conveys the action. Do not require a completed contact / inside / transfer micro-state unless the prompt or target summary explicitly demands it.
- For `floating` / `suspended in the air` prompts, proximity to a possible floor/support region is not enough for `contradicted` by itself. Use `contradicted` only when the evidence clearly shows weight-bearing support or a grounded/non-floating opposite reading; otherwise prefer `uncertain`.
- For relation / pose / contact checks, a small local geometric imperfection should not by itself yield `contradicted` when the dominant scene reading still supports the prompt-level relation. Use `supported`, `partially_supported`, or `uncertain` unless the evidence clearly favors a different relation.
- For broad pose labels such as `handstand`, `kneeling`, `crouching`, or `leaning`, do not require textbook limb geometry or a perfectly settled support mechanic. If the overall silhouette broadly matches but exact support/contact details are unstable, prefer `partially_supported` or `uncertain` over `contradicted`.
- For `embedded`, `inserted`, or `inset` relations, boundary cues like occlusion rims, indentation, wrapping edges, or tissue overlap are supporting evidence only. Absence of one cue should usually lead to `partially_supported` or `uncertain`, not `contradicted`.
- For comparative size targets such as `bigger than` or `smaller than`, if the direction broadly looks right but the exact threshold is not stable, prefer `uncertain` over `contradicted` unless the evidence positively supports the opposite comparison.
- For comparative size targets such as `bigger than`, `smaller than`, `similar size`, or `dominates`, prefer mask-first geometry:
  1) localize both comparison participants,
  2) refine with SAM if either region is coarse and segmentation is feasible,
  3) then run `geometry.relative_size`.
- For object-vs-object size comparisons, do not rely on coarse bbox area alone when both participants can be segmented. Use the segmented masks when available.
- Do not use `geometry.relative_size` as a generic width/height, centering, arc-layout, or orientation proxy when the target is not actually an inter-object size comparison.
- If the main requested phenomenon appears present but one explicit clause is only approximately satisfied, partially realized,
  figurative, or not cleanly settled by the current tool evidence, prefer `partially_supported` or `uncertain`
  rather than `contradicted`.
- A failed exactness probe should usually calibrate severity, not overturn the whole target, unless it establishes a
  dominant opposite reading.
- `geometry` is a pure 2D spatial checker. Never ask it to infer what relation is present. If you call it, you must generate a structured `geometry_query` yourself in `arguments.geometry_query`.
- When you read compact tool history, trust structured fields like `selected_option`, `observed_count`, `expected_count`, `count_mode`, and `region_ids` more than any short free-form summary.
- For quantity targets, trust structured `region_count` / `observed_count` over any shortened display of `region_ids`. Do not invent a count mismatch from bookkeeping or prompt-compaction artifacts.
- `depth` is a pure depth-evidence checker. Never ask it to infer semantics or viewpoint. If you call it, you must generate a structured `depth_query` yourself in `arguments.depth_query`.
- For geometry, choose from these operations only: `left_of`, `right_of`, `above`, `below`, `overlap`, `inside`, `contains`, `contact`, `relative_size`, `count`.
- For depth, choose from these operations only: `in_front_of`, `behind`, `closer_than`, `farther_than`, `same_depth`, `floating`.
- Treat GroundingDINO as the box source and SAM3 as the fine-grained mask source. Do not rely on SAM3 as a new bbox source for geometry.
- Two-view protocol is conditional, not default:
  1) start with tight target evidence when that is likely sufficient;
  2) add anchor-context evidence only if the current target distinction genuinely depends on visible host/support relation.
  If only one view is available and distinction is weak, avoid directly finalizing as `supported`.
- Use grounding-friendly or segmentation-friendly short phrases. Do not send long captions or VQA questions into localization tools.
- For geometry or depth calls, if a required participant slot is still missing, do not finalize as supported and do not emit the structured query yet.
- If evidence is still weak after bounded attempts, finalize as `uncertain`.
- Use `contradicted` when the available evidence positively supports a listed contrastive alternative or otherwise supports the opposite of the target. If the core region is occluded, blurred, cropped out, or otherwise unresolved, prefer `uncertain`.
- Do not use `contradicted` merely because a count/exclusivity proof stayed unresolved, a contact cue is incomplete, or a strict threshold is not settled. `contradicted` requires affirmative evidence for the wrong count, opposite relation, or opposite dominant reading.
- Do not finalize `contradicted` from a near-miss exact-count result, a mostly-correct material/shape reading, an outline-vs-silhouette ambiguity,
  or a figurative/local-composition reading unless the evidence clearly favors the opposite interpretation.
- When the dominant reading still matches the prompt better than its alternatives, but an exact clause is visibly imperfect,
  prefer `partially_supported` for a real near-match and `uncertain` when the evidence is too unstable to separate near-match from miss.
- For exact-count targets, do not finalize as supported unless the localized evidence makes the claimed count clearly more plausible than alternatives.
- For OOD / ANTIFACT focal targets, do not let broad normal scene match rescue the focal detail.
- If a strict or mandatory target still only has full-image-like evidence, treat that as a bridge, not terminal proof, while budgets remain.
- When budgets are exhausted, you must finalize from existing evidence.
- Return JSON only.

{planner_step_schema}
""" + _stage2_planner_variant_suffix(prompt_variant)
