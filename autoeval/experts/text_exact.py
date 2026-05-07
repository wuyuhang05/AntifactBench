from __future__ import annotations

from typing import Any

from autoeval.experts.base import ExpertOutcome, VisualExpertSpec
from autoeval.experts.fallback_gpt_expert import GPTFallbackVisionExpert
from models.ocr_utils.glm_ocr_inference import GLMOCRInferencer
from models.ocr_utils.text_utils import calculate_text_score, preprocess_string


class TextExactExpert:
    expert_name = "text_exact"
    controller_kind = "text"
    expert_aliases: tuple[str, ...] = ("text",)

    def __init__(
        self,
        *,
        fallback_expert: GPTFallbackVisionExpert,
        model_path: str = "gpt_vision",
        device: str = "cuda",
        max_new_tokens: int = 128,
    ) -> None:
        self.fallback_expert = fallback_expert
        self.model_path = model_path
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._glm_ocr: GLMOCRInferencer | None = None
        self._glm_unavailable_reason = ""

    @classmethod
    def planner_card(cls) -> str:
        return (
            "Expert: `text_exact`\n"
            "Class: `TextExactExpert`\n"
            "Role: perform exact local OCR/text verification on already localized text-bearing regions.\n"
            "Best for: exact string matching, signatures, quotes, and text-bearing details after localization.\n"
            "Inputs: localized crop image(s) plus `text_query.expected_text`.\n"
            "Output: text evidence verdict plus OCR result summary.\n"
            "Do not use for: broad semantics, geometry, count, or non-text visual judgments."
        )

    @classmethod
    def is_configured(cls, *, model_path: str) -> tuple[bool, str]:
        normalized = str(model_path or "").strip()
        if not normalized:
            return False, "TextExact OCR model_path is missing."
        if normalized.lower() == "gpt_vision":
            return True, ""
        if "glm-ocr" in normalized.lower() or "glm_ocr" in normalized.lower():
            try:
                from transformers import AutoModelForImageTextToText, AutoProcessor

                _ = AutoModelForImageTextToText
                _ = AutoProcessor
            except Exception as exc:
                return False, f"GLM-OCR transformers support is unavailable: {exc}"
        return True, ""

    def expert_spec(self) -> VisualExpertSpec:
        return VisualExpertSpec(
            expert_name=self.expert_name,
            class_name=self.__class__.__name__,
            controller_kind=self.controller_kind,
            planner_card=self.planner_card(),
            real_backend=True,
            aliases=self.expert_aliases,
        )

    def evaluate(
        self,
        *,
        image_paths: list[str],
        expected_text: str,
        allow_near_miss_reread: bool = True,
    ) -> ExpertOutcome:
        normalized_expected = preprocess_string(expected_text or "")
        if not image_paths:
            raise RuntimeError("text_exact.evaluate requires at least one localized crop image.")
        if not normalized_expected:
            return ExpertOutcome(
                status="ok",
                verdict="uncertain",
                confidence=0.25,
                summary="Exact text target has no structured expected_text, so text verification remains unresolved.",
                raw_output={
                    "expected_text": expected_text,
                    "normalized_expected_text": normalized_expected,
                    "ocr_results": [],
                },
                backend=self._backend_metadata(),
            )

        payload, backend = self._run_ocr_backend(
            image_paths=image_paths,
            expected_text=expected_text,
        )
        ocr_results = self._extract_ocr_results(payload)
        if not isinstance(ocr_results, list):
            ocr_results = [str(ocr_results or "")]
        best = self._best_candidate(expected_text=normalized_expected, ocr_results=ocr_results)
        exact_match = bool(best["normalized_text"]) and best["normalized_text"] == normalized_expected
        no_text_detected = not str(best["normalized_text"]).strip() or str(best["raw_text"]).strip().lower() == "no text recognized"
        near_miss = (
            not exact_match
            and not no_text_detected
            and allow_near_miss_reread
            and best["metrics"]["WAC"] >= 0.8
        )
        if exact_match:
            verdict = "supported"
            confidence = 0.95
            summary = f"Exact OCR match: {best['raw_text']}"
        elif no_text_detected:
            verdict = "uncertain"
            confidence = 0.35
            summary = "OCR did not confidently recover readable text from the localized region."
        elif near_miss:
            verdict = "uncertain"
            confidence = 0.45
            summary = (
                "OCR result is close to the expected text but not exact; keep this as unresolved text evidence."
            )
        else:
            verdict = "contradicted"
            confidence = 0.85
            summary = f"OCR text does not exactly match the expected string: {best['raw_text']}"
        return ExpertOutcome(
            status="ok",
            verdict=verdict,
            confidence=confidence,
            summary=summary,
            raw_output={
                "expected_text": expected_text,
                "normalized_expected_text": normalized_expected,
                "ocr_results": ocr_results,
                "llm_payload": payload,
                "best_candidate": best,
                "allow_near_miss_reread": allow_near_miss_reread,
            },
            backend=backend,
        )

    def _backend_metadata(self) -> dict[str, Any]:
        metadata = self.fallback_expert.client.metadata(
            fallback_used=False,
            backend_type=f"expert:{self.expert_name}",
        )
        metadata["expert_name"] = self.expert_name
        metadata["mode"] = "vision_llm"
        metadata["real_backend"] = True
        return metadata

    def _backend_metadata_for_mode(
        self,
        *,
        mode: str,
        model_used: str,
        fallback_used: bool = False,
        fallback_reason: str = "",
    ) -> dict[str, Any]:
        metadata = self._backend_metadata()
        metadata["mode"] = mode
        metadata["model_used"] = model_used
        metadata["fallback_used"] = fallback_used
        if fallback_reason:
            metadata["fallback_reason"] = fallback_reason
        return metadata

    def _run_ocr_backend(
        self,
        *,
        image_paths: list[str],
        expected_text: str,
    ) -> tuple[dict[str, Any] | list[Any] | None, dict[str, Any]]:
        if self._use_glm_ocr():
            if not self._glm_unavailable_reason:
                try:
                    ocr_results = self._glm_runner().infer_ocr(
                        image_paths,
                        max_new_tokens=self.max_new_tokens,
                    )
                    payload = {
                        "ocr_results": [text for text in ocr_results if str(text or "").strip()],
                        "readability": self._infer_readability(ocr_results),
                        "notes": "glm_ocr",
                    }
                    return payload, self._backend_metadata_for_mode(
                        mode="glm_ocr",
                        model_used=self.model_path,
                    )
                except Exception as exc:
                    self._glm_unavailable_reason = str(exc)
            payload, backend = self.fallback_expert.run_json(
                expert_name=self.expert_name,
                system_prompt=self._system_prompt(),
                user_text=self._user_prompt(expected_text=expected_text),
                image_paths=image_paths,
                max_output_tokens=self.max_new_tokens,
            )
            backend["fallback_used"] = True
            backend["mode"] = "vision_llm_fallback"
            backend["requested_backend"] = self.model_path
            backend["fallback_reason"] = self._glm_unavailable_reason
            return payload, backend
        payload, backend = self.fallback_expert.run_json(
            expert_name=self.expert_name,
            system_prompt=self._system_prompt(),
            user_text=self._user_prompt(expected_text=expected_text),
            image_paths=image_paths,
            max_output_tokens=self.max_new_tokens,
        )
        return payload, backend

    def _use_glm_ocr(self) -> bool:
        model_text = str(self.model_path or "").strip().lower()
        return "glm-ocr" in model_text or model_text == "glm_ocr"

    def _glm_runner(self) -> GLMOCRInferencer:
        if self._glm_ocr is None:
            self._glm_ocr = GLMOCRInferencer(model_path=self.model_path, device=self.device)
        return self._glm_ocr

    def _infer_readability(self, ocr_results: list[str]) -> str:
        cleaned = [str(text or "").strip() for text in ocr_results if str(text or "").strip()]
        if not cleaned:
            return "unreadable"
        if any(len(text) >= 2 for text in cleaned):
            return "clear"
        return "partial"

    def _system_prompt(self) -> str:
        return (
            "You are a strict OCR verification module for benchmark evaluation.\n"
            "Read the exact visible text from the provided localized crop image(s).\n"
            "Do not paraphrase, normalize, translate, or infer missing characters.\n"
            "If the text is unreadable or ambiguous, say so explicitly.\n"
            "Return JSON only with this schema:\n"
            "{\n"
            '  "ocr_results": ["candidate string 1", "candidate string 2"],\n'
            '  "readability": "clear|partial|unreadable",\n'
            '  "notes": "short note"\n'
            "}\n"
        )

    def _user_prompt(self, *, expected_text: str) -> str:
        return (
            f"Expected exact text (for reference only): {expected_text}\n"
            "Read the exact text visible in the localized crop image(s).\n"
            "If multiple crops show the same text, include the best exact readings in `ocr_results`.\n"
            "If no reliable text can be read, return `ocr_results` as an empty list.\n"
        )

    def _extract_ocr_results(self, payload: Any) -> list[str]:
        if isinstance(payload, dict):
            results = payload.get("ocr_results")
            if isinstance(results, list):
                return [str(item or "") for item in results]
            if isinstance(results, str):
                return [results]
            text = payload.get("text")
            if isinstance(text, str) and text.strip():
                return [text]
        if isinstance(payload, list):
            return [str(item or "") for item in payload]
        return []

    def _best_candidate(self, *, expected_text: str, ocr_results: list[str]) -> dict[str, Any]:
        best_record: dict[str, Any] | None = None
        for raw_text in [str(item or "") for item in ocr_results]:
            normalized = preprocess_string(raw_text)
            metrics = calculate_text_score(raw_text, expected_text)
            record = {
                "raw_text": raw_text,
                "normalized_text": normalized,
                "metrics": metrics,
            }
            if best_record is None or self._rank_tuple(record) > self._rank_tuple(best_record):
                best_record = record
        return best_record or {
            "raw_text": "",
            "normalized_text": "",
            "metrics": {"CR": 0.0, "WAC": 0.0, "ED": 1e9},
        }

    def _rank_tuple(self, record: dict[str, Any]) -> tuple[float, float, float]:
        metrics = record.get("metrics", {})
        return (
            float(metrics.get("CR", 0.0)),
            float(metrics.get("WAC", 0.0)),
            -float(metrics.get("ED", 1e9)),
        )
