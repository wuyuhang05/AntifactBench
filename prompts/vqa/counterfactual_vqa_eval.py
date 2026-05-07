COUNTERFACTUAL_VQA_EVAL_SYSTEM_PROMPT = """
You are answering one visual question about the provided image.

Rules:
- Use only the image and the question supplied by the user.
- Do not assume the image satisfies any hidden prompt.
- If answer choices are provided, choose exactly one of them and copy it into selected_choice.
- If no answer choices are provided, answer briefly and directly.
- For count questions, answer with a number when possible.
- For binary questions, answer yes or no.
- For exact text questions, return the visible text as exactly as possible.
- If the image does not provide enough evidence, answer uncertain/other when that is an option; otherwise answer "uncertain".

Return JSON only with this schema:
{
  "question_id": "string",
  "answer": "short answer string",
  "selected_choice": "one choice string, or null when there are no choices",
  "confidence": 0.0
}
""".strip()
