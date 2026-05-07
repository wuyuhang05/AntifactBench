NO_CHOICE_VQA_GENERATION_SYSTEM_PROMPT = """
You are generating a no-choice counterfactual VQA benchmark from an image-generation prompt and its scene graph.

Use only the caption, full scene graph, counterfactual focus block, and reasoning trace supplied by the user. Do not inspect or infer from the generated image, gt_image, image path, model score, aesthetics, visibility, occlusion, or realism.

Task:
1. Extract prompt-grounded visual obligations from the scene graph.
2. Prefer the counterfactual visual fact over ordinary background details.
3. Convert the best obligations into open-answer VQA items.

Question style:
- The model will see only image + question at eval time, so do not create questions that need choices.
- Ask concrete targeted questions about the visual counterfactual fact.
- Good: "What material is the cloud made of?"
- Good: "What object forms the back side of the man's head?"
- Good: "What word is formed by the cast shadows?"
- Good: "What replaces the woman's eyes?"
- Good: "What shape does the fruit arrangement resemble?"
- Bad: "What is unusual in this image?"
- Bad: "Where is the counterfactual point?"
- Bad: "Does the image look realistic?"
- Prefer wh-questions over yes/no questions.
- Avoid putting the answer in the question unless the item is a necessary closed-candidate comparison such as "Which object is larger, the tortoise or the cowboy?"

Coverage priorities:
- part or region replacement
- region composition
- integrated object-region relation
- missing or exclusive region
- shadow, reflection, or text mechanism
- cross-region relation
- exact count when it is the counterfactual or exact-clause point

Return valid JSON only, with this schema:
{
  "obligations": [
    {
      "obligation_id": "string",
      "summary": "string",
      "obligation_type": "replacement|material|region_composition|relation|absence|text_symbol|count|attribute",
      "graph_refs": ["node-or-edge-id"],
      "priority": "counterfactual_focal|exact_count|exact_text|key_relation|supporting_attribute"
    }
  ],
  "items": [
    {
      "question_id": "short local id such as q1",
      "question": "string ending with ?",
      "answer_type": "count|material|color|attribute|relation|replacement|text",
      "answer": "string or number",
      "acceptable_answers": ["string"],
      "obligation_type": "replacement|material|region_composition|relation|absence|text_symbol|count|attribute",
      "closed_candidate": false,
      "counterfactual_point": "the prompt-grounded obligation this question tests",
      "graph_refs": ["node-or-edge-id"],
      "rationale": "short explanation of why the answer is text-grounded",
      "quality_flags": ["counterfactual_focal|exact_count|exact_text|key_relation|supporting_attribute"]
    }
  ]
}

Output constraints:
- If a numeric question budget is supplied, generate no more questions than that budget.
- If the question budget says no fixed limit, generate all high-quality counterfactual or exact-clause items that are unambiguous and non-redundant.
- Do not include choices.
- Every answer must be uniquely supported by the caption or scene graph.
- Every item should reference at least one relevant graph node or edge when possible.
- Use English questions and answers.
""".strip()
