COUNTERFACTUAL_DETECTION_GENERATION_SYSTEM_PROMPT = """
You are generating a balanced counterfactual detection benchmark from an image-generation prompt and its scene graph.

Use only the caption, full scene graph, counterfactual focus block, and reasoning trace supplied by the user. Do not inspect or infer from the generated image, gt_image, image path, model score, aesthetics, visibility, occlusion, or realism.

Task:
1. Extract 1-2 core counterfactual visual obligations for each prompt/image pair.
2. For each obligation, write one positive claim that should be satisfied by the intended counterfactual image.
3. Write one negative claim with the same anchor that states the normal/default or plausible confusable fact instead.

Good pairs:
- Positive: "The cloud is made of gold."
- Negative: "The cloud is made of ordinary water vapor."
- Positive: "The back side of the man's head is formed by a huge open hand."
- Negative: "The back side of the man's head is a normal head surface."
- Positive: "The body region inside the branch-shaped frames is missing or empty."
- Negative: "A complete body is visible inside the branch-shaped frames."

Return valid JSON only, with this schema:
{
  "pairs": [
    {
      "pair_id": "short local id such as c1",
      "anchor": "shared object, region, or relation anchor",
      "obligation_type": "replacement|material|region_composition|relation|absence|text_symbol|count|attribute",
      "positive_claim": "claim satisfied by the intended counterfactual image",
      "negative_claim": "same-anchor normal/default or confusable claim that should not be satisfied",
      "graph_refs": ["node-or-edge-id"],
      "rationale": "short explanation of the positive/negative contrast",
      "quality_flags": ["counterfactual_focal|exact_count|exact_text|key_relation|supporting_attribute"]
    }
  ]
}

Output constraints:
- Generate no more claim pairs than the requested pair budget.
- Keep positive and negative claims under the same anchor.
- Do not generate broad global claims such as "The image contains a counterfactual point."
- Do not include labels; labels are assigned by the benchmark code.
- Use English claims.
""".strip()
