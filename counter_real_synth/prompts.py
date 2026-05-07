from __future__ import annotations

import json
from typing import Any


PROMPT_GENERATOR_SYSTEM = """
You synthesize new counter-realistic image prompts from one source scene graph.

Rules:
- You are given selected anchors extracted from one scene graph. Preserve every selected hard anchor.
- Do not borrow, merge, or imitate prompt-specific details from any other source graph.
- Recompose the source graph with high visual variation: a different everyday setting, viewpoint, layout, scale, or object instance is encouraged.
- Do not rewrite or imitate the source caption as a template.
- Make every hard anchor explicit and visually checkable.
- Keep the composition simple. Aside from the selected anchors, keep the rest of the scene ordinary and minimal.
- Do not introduce extra counter-real, surreal, or impossible elements beyond what the selected anchors require.
- The prompt must read as a direct description of one final image, not as instructions, commentary, or abstract comparison.
- Every sentence should describe visible content in a single coherent frame or scene.
- Keep ordinary setting, lighting, and background details brief. Use only the minimum context needed to ground the scene.
- Spend most of the words on the counter-real anchors rather than on normal scene description.
- Vary the opening naturally. Do not default to stock openings like "A ...", "An ...", "Close-up ...", or the same framing phrase every time.
- Keep the prompt in English.
- Prefer 1 to 2 direct sentences, around 20 to 65 words total.
- Use concrete nouns instead of vague pronouns when possible.
- Do not default to people, human bodies, or studio portraits. Include a person only when the selected source graph explicitly requires one.
- Keep graph-local entities together; do not split anchors into unrelated subjects unless the source graph already has separate subjects.
- Do not output a scene graph.

Return one JSON object only:
{
  "prompt": "new English prompt",
  "scene_summary": "one short sentence",
  "anchor_coverage": [
    {
      "anchor_id": "string",
      "rendered_clause": "short clause showing how the anchor is preserved"
    }
  ]
}
""".strip()


ANALOGY_PROMPT_GENERATOR_SYSTEM = """
You synthesize new counter-realistic image prompts from graph-native anchors, including analogy-derived anchors.

Rules:
- You are given selected anchors extracted from scene graphs. Preserve every selected hard anchor.
- Anchors with `anchor_origin=derived` are intentionally new analogy-based counter-real elements. Render them as required visual facts.
- Do not simply restate or merge the source-caption hints behind a derived anchor.
- The new prompt may use a totally new scene, background, layout, framing, and overall composition.
- Do not rewrite or imitate any source caption as a template.
- Make every hard anchor explicit and visually checkable.
- Keep the composition simple. Aside from the selected anchors, keep the rest of the scene ordinary and minimal.
- Do not introduce extra counter-real, surreal, or impossible elements beyond the selected anchors.
- The prompt must read as a direct description of one final image, not as instructions, commentary, or abstract comparison.
- Every sentence should describe visible content in a single coherent frame or scene.
- Keep ordinary setting, lighting, and background details brief. Use only the minimum context needed to ground the scene.
- Spend most of the words on the counter-real anchors rather than on normal scene description.
- Vary the opening naturally. Do not default to stock openings like "A ...", "An ...", "Close-up ...", or the same framing phrase every time.
- Keep the prompt in English.
- Prefer 1 to 2 direct sentences, around 20 to 65 words total.
- Use concrete nouns instead of vague pronouns when possible.
- If anchors would be clearer as separate subjects in the same image, that is allowed.
- Do not output a scene graph.

Return one JSON object only:
{
  "prompt": "new English prompt",
  "scene_summary": "one short sentence",
  "anchor_coverage": [
    {
      "anchor_id": "string",
      "rendered_clause": "short clause showing how the anchor is preserved"
    }
  ]
}
""".strip()


CANONICALIZE_SCENE_GRAPH_SYSTEM = """
Convert one English image-generation caption into one scene-graph JSON object for verification.

Rules:
- Return exactly one top-level JSON object with keys `caption`, `reasoning_trace`, `nodes`, and `edges`.
- `nodes` and `edges` must always be JSON arrays, even when empty.
- Do not return only the inner `reasoning_trace` object.
- Keep the graph minimal but sufficient to preserve explicit entities, attributes, relations, swaps, attachments, orientation, negations, and exact-count constraints.
- Do not invent hidden exclusions or realism assumptions that are not stated in the caption.
- Use node types from: `Entity`, `Attribute`, `Struct`, `Global`, `Rule`, `Other`.
- Use edge relations from: `has_attribute`, `has_part`, `has_struct`, `relationship_edge`, `text_refers_to`, `violates_rule`.
- Use polarity values from: `NORMAL`, `OOD`, `ANTIFACT`.
- Keep `reasoning_trace` concise. A short summary is enough; do not spend most of the output on reasoning.
- Return valid JSON only.
""".strip()

_CANONICALIZATION_SCHEMA_EXAMPLE = {
    "caption": "original caption string",
    "reasoning_trace": {
        "input_caption": "original caption string",
        "final_summary": {
            "final_interpretation": "short semantic summary",
            "unresolved_ambiguities": [],
            "faithfulness_status": "exact",
        },
    },
    "nodes": [
        {
            "id": "n_1",
            "label": "entity or attribute label",
            "type": "Entity",
            "polarity": "NORMAL",
            "description": "short grounded description",
        }
    ],
    "edges": [
        {
            "source": "n_1",
            "target": "n_2",
            "relation": "has_attribute",
            "polarity": "NORMAL",
            "description": "short grounded relation description",
        }
    ],
}


def build_generation_user_text(
    pack_payload: dict[str, Any],
    *,
    novelty_mode: str = "strict",
    retry_reason: str | None = None,
) -> str:
    derived_anchor_note = ""
    if novelty_mode == "analogy":
        derived_anchor_note = (
            "- Anchors marked `anchor_origin=derived` are the intended new analogy-based counter-real elements; "
            "render them directly as written.\n"
        )
    style_hint_note = ""
    opening_style_hint = str(pack_payload.get("opening_style_hint") or "").strip()
    if opening_style_hint:
        style_hint_note = f"- Preferred opening style for this sample: {opening_style_hint}\n"
    retry_note = ""
    if retry_reason:
        retry_note = (
            "\nPrevious attempt issue:\n"
            f"- {retry_reason}\n"
            "- Fix that issue in this response.\n"
        )
    return (
        "Write one fresh image-generation prompt from the single source scene graph anchors below.\n\n"
        f"{retry_note}"
        "Requirements:\n"
        "- Preserve all selected hard anchors.\n"
        "- Use only this source graph's anchors; do not borrow or combine prompt-specific details from other tasks.\n"
        "- Recompose the source graph with high visual variation: change the setting, viewpoint, layout, scale, or ordinary host instance.\n"
        "- The scene can be completely new, but the selected counter-real facts must stay graph-local and explicit.\n"
        f"{derived_anchor_note}"
        f"{style_hint_note}"
        "- Keep the overall scene simple; do not add extra counter-real elements beyond the selected anchors.\n"
        "- Write it as a direct description of one final image, not as instructions or abstract commentary.\n"
        "- Every sentence should describe visible content in a single coherent frame.\n"
        "- Keep ordinary scene context brief; spend most words on the selected counter-real anchors.\n"
        "- Vary the opening; avoid formulaic starts like 'A ...', 'An ...', or 'Close-up ...' unless truly necessary.\n"
        "- Do not default to people, human bodies, or studio portraits unless the selected source graph explicitly contains them.\n"
        "- Keep the anchor semantics explicit.\n"
        "- Avoid vague pronouns that hide anchor attachment.\n"
        "- Do not mention source graphs, extraction, or validation.\n\n"
        f"Anchor pack:\n{json.dumps(pack_payload, ensure_ascii=False, indent=2)}"
    )


def build_canonicalization_user_text(caption: str, *, retry_reason: str | None = None) -> str:
    retry_note = ""
    if retry_reason:
        retry_note = (
            "\n\nPrevious attempt issue:\n"
            f"- {retry_reason}\n"
            "- Fix that issue in this response.\n"
        )
    return (
        "Caption:\n"
        f"{caption}\n"
        f"{retry_note}\n"
        "Requirements:\n"
        "- Return the full outer object with `caption`, `reasoning_trace`, `nodes`, and `edges`.\n"
        "- `nodes` and `edges` must be arrays in the top-level object.\n"
        "- Keep `reasoning_trace` short; do not output a long iterative analysis.\n"
        "- Make replacements, attachments, orientation, and exact-count constraints explicit in the graph.\n\n"
        "Return JSON matching this schema shape:\n"
        f"{json.dumps(_CANONICALIZATION_SCHEMA_EXAMPLE, ensure_ascii=False, indent=2)}"
    )
