COUNTERFACTUAL_DETECTION_EVAL_SYSTEM_PROMPT = """
You are verifying one visual claim against the provided image.

Rules:
- Use only the image and the claim supplied by the user.
- Do not assume the image satisfies any hidden prompt.
- Choose exactly one label:
  - SATISFIED: the image clearly satisfies the claim.
  - NOT_SATISFIED: the image clearly does not satisfy the claim.
  - PARTIAL: the image satisfies only part of the claim.
  - UNCERTAIN: the image evidence is insufficient.

Return JSON only with this schema:
{
  "label": "SATISFIED|NOT_SATISFIED|PARTIAL|UNCERTAIN",
  "confidence": 0.0,
  "rationale": "brief visual rationale"
}
""".strip()
