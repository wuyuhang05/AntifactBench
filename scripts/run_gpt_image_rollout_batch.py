from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError

from run_gpt_image_batch import (
    OpenAIImageClientFactory,
    SlidingWindowRateLimiter,
    append_jsonl,
    estimate_prompt_tokens,
    invoke_image_generation,
    read_jsonl,
    recommend_workers,
    resolve_api_config,
    save_image_bytes,
    write_json,
)


RELATION_KEYWORDS = (
    'attached', 'attach', 'connected', 'connects', 'embedded', 'inside', 'replaced by',
    'instead of', 'fused', 'merged', 'wraps around', 'wrap around', 'fills', 'occupying',
    'in the eye socket', 'cut open', 'extends outward', 'where the', 'where a', 'where an',
)
COUNT_KEYWORDS = (
    'exactly one', 'single', 'pair of', 'both', 'two', 'three', 'four', 'five',
    'six', 'seven', 'eight', 'nine', 'ten',
)
VISIBILITY_KEYWORDS = (
    'fully visible', 'clearly visible', 'visible', 'centered', 'cut open', 'interior',
    'inside', 'embedded', 'revealing', 'shown', 'in frame',
)
BACKGROUND_KEYWORDS = (
    'plain', 'simple', 'neutral', 'ordinary', 'rest of the scene', 'otherwise',
    'non-distracting', 'minimal', 'simple background',
)
TEXT_MODEL_ALIASES = {
    'gpt5': 'gpt-5-2025-08-07',
    'gpt5.2': 'gpt-5.2-2025-12-11',
    'gpt5.4': 'gpt-5.4-2026-03-05',
}
HINT_GUIDANCE = {
    'relation_emphasis': 'Make the exact attachment, replacement, or contact point explicit and easy to read.',
    'count_emphasis': 'Honor the exact count described, with no extra copies or duplicated transformed parts.',
    'visibility_emphasis': 'Keep the transformed region centered, fully in frame, and clearly visible.',
    'identity_emphasis': 'The transformed element should read unmistakably as the described object itself, not merely resemble it.',
    'background_simplify': 'Keep the rest of the scene plain and non-distracting.',
    'replacement_completeness': 'Show the replacement as complete, with no leftover ordinary material where the transformed element should be.',
}
ISSUE_TARGET_TO_HINTS = {
    'RELATION': ('relation_emphasis', 'visibility_emphasis'),
    'MAINOBJ': ('identity_emphasis', 'visibility_emphasis'),
    'NUMBER': ('count_emphasis',),
    'BG': ('background_simplify',),
    'PART': ('visibility_emphasis', 'relation_emphasis'),
    'LOGIC': ('replacement_completeness', 'identity_emphasis'),
    'SHAPE': ('identity_emphasis',),
}
RECOMMENDATION_TO_HINTS = {
    'strengthen_contact_attachment_anchor': ('relation_emphasis', 'visibility_emphasis'),
    'make_counterfactual_object_identity_more_explicit': ('identity_emphasis',),
    'reduce_exact_count_load': ('count_emphasis',),
    'specify_framing_and_visibility': ('visibility_emphasis',),
    'simplify_non_counterfactual_background': ('background_simplify',),
    'separate_global_rewrite_from_count': ('replacement_completeness', 'identity_emphasis'),
    'trim_prompt_details_outside_counterfactual_core': ('background_simplify',),
}


@dataclass(frozen=True)
class BasePromptSample:
    sample_id: str
    base_prompt: str
    attempt_id: int | None
    canonicalized_graph: dict[str, Any] | None
    prior_eval_label: str | None
    prior_eval_score: float | None
    prior_textual_human_label: str | None
    prior_issue_tags: tuple[str, ...]
    prior_recommendation_tags: tuple[str, ...]
    prior_internal_error_descriptions: tuple[str, ...]
    prior_external_error_descriptions: tuple[str, ...]
    prior_uncertainty_descriptions: tuple[str, ...]
    prior_selected_target_summaries: tuple[str, ...]
    prior_feedback_summary: str
    prior_feedback_signature: str | None


@dataclass(frozen=True)
class MicroPromptVariant:
    prompt_variant_type: str
    prompt: str
    micro_hints: tuple[str, ...]
    micro_prompt_source: str
    micro_prompt_model: str | None


@dataclass(frozen=True)
class GenerationTask:
    sample_id: str
    prompt: str
    attempt_id: int | None
    generation_id: str
    variant_index: int
    rollout_strategy: str
    prompt_variant_type: str
    base_prompt: str
    micro_hints: tuple[str, ...]
    micro_prompt_source: str
    micro_prompt_model: str | None
    prior_eval_label: str | None
    prior_feedback_signature: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Generate rollout images with exact repeats and micro-prompt variants.')
    parser.add_argument('--input-jsonl', default='outputs/counter_real_synth_1000_image_desc_gpt54_run1/passed_samples.jsonl')
    parser.add_argument('--output-dir', default='outputs/gpt_image_1p5_rollout_run1')
    parser.add_argument('--model', default='gpt-image-1.5')
    parser.add_argument('--max-images', type=int, default=1000)
    parser.add_argument('--exact-repeats', type=int, default=3)
    parser.add_argument('--micro-variant-count', type=int, default=3)
    parser.add_argument('--micro-prompt-source', choices=('heuristic', 'llm'), default='heuristic')
    parser.add_argument('--micro-llm-model', default='gpt5.2')
    parser.add_argument('--micro-llm-max-output-tokens', type=int, default=300)
    parser.add_argument('--micro-llm-max-workers', type=int, default=0, help='0 means auto-compute from rate limits.')
    parser.add_argument('--micro-llm-qpm', type=int, default=0, help='0 means reuse --qpm.')
    parser.add_argument('--micro-llm-tpm', type=int, default=0, help='0 means reuse --tpm.')
    parser.add_argument('--max-workers', type=int, default=0, help='0 means auto-compute from rate limits.')
    parser.add_argument('--qpm', type=int, default=500)
    parser.add_argument('--tpm', type=int, default=5_000_000)
    parser.add_argument('--assumed-latency-seconds', type=float, default=6.0)
    parser.add_argument('--utilization', type=float, default=0.85)
    parser.add_argument('--size', default='1024x1024')
    parser.add_argument('--quality', default='medium')
    parser.add_argument('--output-format', choices=('png', 'jpeg', 'webp'), default='jpeg')
    parser.add_argument('--output-compression', type=int, default=90)
    parser.add_argument('--moderation', choices=('auto', 'low'), default='auto')
    parser.add_argument('--background', choices=('opaque', 'transparent', 'auto'), default='auto')
    parser.add_argument('--timeout-seconds', type=float, default=180.0)
    parser.add_argument('--max-retries', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--api-key-env', default='API_KEY')
    parser.add_argument('--base-url-env', default='BASE_URL')
    return parser.parse_args()


def load_base_prompt_samples(path: Path, *, max_images: int) -> list[BasePromptSample]:
    def normalized_list(payload: Any) -> tuple[str, ...]:
        if not isinstance(payload, list):
            return ()
        values = [normalize_space(str(item)) for item in payload]
        return tuple(value for value in values if value)

    samples: list[BasePromptSample] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            payload = json.loads(line)
            base_prompt = str(payload.get('generated_prompt') or '').strip()
            sample_id = str(payload.get('sample_id') or '').strip()
            if not sample_id or not base_prompt:
                continue
            attempt_value = payload.get('attempt_id')
            attempt_id = int(attempt_value) if isinstance(attempt_value, int) else None
            graph = payload.get('canonicalized_graph') if isinstance(payload.get('canonicalized_graph'), dict) else None
            prior_score = payload.get('prior_eval_score')
            try:
                normalized_prior_score = float(prior_score) if prior_score is not None else None
            except (TypeError, ValueError):
                normalized_prior_score = None
            samples.append(
                BasePromptSample(
                    sample_id=sample_id,
                    base_prompt=base_prompt,
                    attempt_id=attempt_id,
                    canonicalized_graph=graph,
                    prior_eval_label=normalize_space(str(payload.get('prior_eval_label') or '')) or None,
                    prior_eval_score=normalized_prior_score,
                    prior_textual_human_label=normalize_space(str(payload.get('prior_textual_human_label') or '')) or None,
                    prior_issue_tags=normalized_list(payload.get('prior_issue_tags')),
                    prior_recommendation_tags=normalized_list(payload.get('prior_recommendation_tags')),
                    prior_internal_error_descriptions=normalized_list(payload.get('prior_internal_error_descriptions')),
                    prior_external_error_descriptions=normalized_list(payload.get('prior_external_error_descriptions')),
                    prior_uncertainty_descriptions=normalized_list(payload.get('prior_uncertainty_descriptions')),
                    prior_selected_target_summaries=normalized_list(payload.get('prior_selected_target_summaries')),
                    prior_feedback_summary=normalize_space(str(payload.get('prior_feedback_summary') or '')),
                    prior_feedback_signature=normalize_space(str(payload.get('prior_feedback_signature') or '')) or None,
                )
            )
            if len(samples) >= max_images:
                break
    return samples


def normalize_space(text: str) -> str:
    return ' '.join(str(text or '').split()).strip()


def graph_text_blob(graph: dict[str, Any] | None) -> str:
    if not isinstance(graph, dict):
        return ''
    parts: list[str] = []
    for key in ('caption',):
        value = graph.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    reasoning = graph.get('reasoning_trace')
    if isinstance(reasoning, dict):
        for key in ('input_caption',):
            value = reasoning.get(key)
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
        final_summary = reasoning.get('final_summary')
        if isinstance(final_summary, dict):
            for key in ('final_interpretation',):
                value = final_summary.get(key)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())
    for node in graph.get('nodes', []) if isinstance(graph.get('nodes'), list) else []:
        if isinstance(node, dict):
            for key in ('label', 'description', 'type', 'polarity'):
                value = node.get(key)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())
    for edge in graph.get('edges', []) if isinstance(graph.get('edges'), list) else []:
        if isinstance(edge, dict):
            for key in ('relation', 'description', 'polarity'):
                value = edge.get(key)
                if isinstance(value, str) and value.strip():
                    parts.append(value.strip())
    return ' '.join(parts).lower()


def contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


def graph_has_ood_or_antifact(graph: dict[str, Any] | None) -> bool:
    if not isinstance(graph, dict):
        return False
    for item in list(graph.get('nodes', [])) + list(graph.get('edges', [])):
        if isinstance(item, dict) and str(item.get('polarity', '')).strip().upper() in {'OOD', 'ANTIFACT'}:
            return True
    return False


def parse_issue_target_from_tag(tag: str) -> str | None:
    normalized = normalize_space(tag).upper()
    if not normalized:
        return None
    if normalized.startswith('TARGET:'):
        return normalized.split(':', 1)[1].strip() or None
    return normalized if normalized in ISSUE_TARGET_TO_HINTS else None


def infer_micro_hint_pool(
    base_prompt: str,
    graph: dict[str, Any] | None,
    *,
    prior_eval_label: str | None = None,
    prior_issue_tags: tuple[str, ...] = (),
    prior_recommendation_tags: tuple[str, ...] = (),
    prior_internal_error_descriptions: tuple[str, ...] = (),
    prior_external_error_descriptions: tuple[str, ...] = (),
    prior_uncertainty_descriptions: tuple[str, ...] = (),
) -> list[tuple[str, str]]:
    text = f'{base_prompt} {graph_text_blob(graph)}'.lower()
    feedback_text = ' '.join(
        [
            *prior_internal_error_descriptions,
            *prior_external_error_descriptions,
            *prior_uncertainty_descriptions,
        ]
    ).lower()
    relation = contains_any(text, RELATION_KEYWORDS) or contains_any(feedback_text, RELATION_KEYWORDS)
    count = contains_any(text, COUNT_KEYWORDS) or 'count' in feedback_text or 'duplicate' in feedback_text or 'extra' in feedback_text
    visibility = (
        contains_any(text, VISIBILITY_KEYWORDS)
        or contains_any(feedback_text, VISIBILITY_KEYWORDS)
        or any(keyword in feedback_text for keyword in ('cropped', 'obstructed', 'out of frame', 'framing', 'junction'))
    )
    background = contains_any(text, BACKGROUND_KEYWORDS)
    identity = graph_has_ood_or_antifact(graph) or any(keyword in feedback_text for keyword in ('identity', 'read as', 'resembles', 'not merely', 'unmistakable'))
    incomplete_replacement = any(
        keyword in feedback_text
        for keyword in ('leftover', 'remain', 'remaining', 'not fully', 'partial', 'partially', 'incomplete', 'continuity')
    )

    ordered_names: list[str] = []
    seen_names: set[str] = set()

    def add(name: str) -> None:
        if name in HINT_GUIDANCE and name not in seen_names:
            seen_names.add(name)
            ordered_names.append(name)

    if relation:
        add('relation_emphasis')
    if count:
        add('count_emphasis')
    if visibility:
        add('visibility_emphasis')
    if identity:
        add('identity_emphasis')
    if background:
        add('background_simplify')
    if incomplete_replacement:
        add('replacement_completeness')

    label = normalize_space(prior_eval_label or '').upper()
    if label == 'MISSING_OR_OPPOSITE':
        for name in ('identity_emphasis', 'replacement_completeness', 'relation_emphasis'):
            add(name)
    elif label == 'CLEAR_DEVIATION':
        for name in ('relation_emphasis', 'visibility_emphasis'):
            add(name)
        if count:
            add('count_emphasis')

    for tag in prior_issue_tags:
        parsed = parse_issue_target_from_tag(str(tag))
        for name in ISSUE_TARGET_TO_HINTS.get(parsed or '', ()):  # type: ignore[arg-type]
            add(name)
    for tag in prior_recommendation_tags:
        for name in RECOMMENDATION_TO_HINTS.get(normalize_space(str(tag)), ()):  # type: ignore[arg-type]
            add(name)

    for name in ('identity_emphasis', 'visibility_emphasis', 'background_simplify'):
        add(name)
    return [(name, HINT_GUIDANCE[name]) for name in ordered_names]


def infer_micro_hint_pool_for_sample(sample: BasePromptSample) -> list[tuple[str, str]]:
    return infer_micro_hint_pool(
        sample.base_prompt,
        sample.canonicalized_graph,
        prior_eval_label=sample.prior_eval_label,
        prior_issue_tags=sample.prior_issue_tags,
        prior_recommendation_tags=sample.prior_recommendation_tags,
        prior_internal_error_descriptions=sample.prior_internal_error_descriptions,
        prior_external_error_descriptions=sample.prior_external_error_descriptions,
        prior_uncertainty_descriptions=sample.prior_uncertainty_descriptions,
    )


def build_prior_feedback_context(sample: BasePromptSample) -> str:
    lines: list[str] = []
    if sample.prior_eval_label:
        score_text = f' at score {sample.prior_eval_score:.4f}' if sample.prior_eval_score is not None else ''
        lines.append(f'- Previous weak result: {sample.prior_eval_label}{score_text}.')
    if sample.prior_feedback_summary:
        lines.append(f'- Prior failure summary: {sample.prior_feedback_summary}')
    if sample.prior_issue_tags:
        lines.append(f"- Prior issue tags: {', '.join(sample.prior_issue_tags[:6])}.")
    if sample.prior_recommendation_tags:
        lines.append(f"- Prior recommendation tags: {', '.join(sample.prior_recommendation_tags[:6])}.")
    if sample.prior_selected_target_summaries:
        joined = ' | '.join(sample.prior_selected_target_summaries[:3])
        lines.append(f'- Key targets that must read correctly: {joined}')
    return '\n'.join(lines)


def resolve_text_model_name(model_name: str) -> str:
    return TEXT_MODEL_ALIASES.get(model_name, model_name)


def extract_chat_completion_text(response: Any) -> str:
    payload = response.model_dump() if hasattr(response, 'model_dump') else response
    if not isinstance(payload, dict):
        return str(payload)
    choices = payload.get('choices')
    if isinstance(choices, list) and choices:
        message = choices[0].get('message', {})
        if isinstance(message, dict):
            content = message.get('content', '')
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict):
                        text = item.get('text')
                        if isinstance(text, str):
                            parts.append(text)
                return '\n'.join(parts)
    return ''


def extract_json_object(text: str) -> dict[str, Any]:
    text = str(text or '').strip()
    if not text:
        raise ValueError('empty llm response')
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or end <= start:
        raise ValueError('llm response did not contain a JSON object')
    payload = json.loads(text[start:end + 1])
    if not isinstance(payload, dict):
        raise ValueError('llm response JSON root is not an object')
    return payload


def build_heuristic_micro_variants(
    sample: BasePromptSample,
    variant_count: int,
    *,
    source_name: str,
    exclude_prompts: set[str] | None = None,
) -> list[MicroPromptVariant]:
    if variant_count <= 0:
        return []
    pool = infer_micro_hint_pool_for_sample(sample)
    prompt_variants: list[MicroPromptVariant] = []
    seen_prompts: set[str] = set(exclude_prompts or set())

    def add_variant(name: str, suffixes: list[str], hints: tuple[str, ...]) -> None:
        prompt = normalize_space(' '.join([sample.base_prompt.strip(), *[item.strip() for item in suffixes if item.strip()]]))
        if not prompt or prompt == normalize_space(sample.base_prompt) or prompt in seen_prompts:
            return
        seen_prompts.add(prompt)
        prompt_variants.append(
            MicroPromptVariant(
                prompt_variant_type=name,
                prompt=prompt,
                micro_hints=hints,
                micro_prompt_source=source_name,
                micro_prompt_model=None,
            )
        )

    for name, suffix in pool:
        add_variant(name, [suffix], (name,))
        if len(prompt_variants) >= variant_count:
            return prompt_variants[:variant_count]

    for index in range(len(pool)):
        for next_index in range(index + 1, len(pool)):
            first_name, first_suffix = pool[index]
            second_name, second_suffix = pool[next_index]
            combo_name = f'{first_name}+{second_name}'
            add_variant(combo_name, [first_suffix, second_suffix], (first_name, second_name))
            if len(prompt_variants) >= variant_count:
                return prompt_variants[:variant_count]
    return prompt_variants[:variant_count]


def build_micro_prompt_llm_request(
    *,
    sample: BasePromptSample,
    variant_count: int,
) -> str:
    hint_pool = infer_micro_hint_pool_for_sample(sample)
    graph_blob = normalize_space(graph_text_blob(sample.canonicalized_graph))
    graph_blob = graph_blob[:1200] if graph_blob else ''
    hint_lines = '\n'.join(f'- {name}: {guidance}' for name, guidance in hint_pool)
    feedback_context = build_prior_feedback_context(sample)
    priority_line = ''
    if sample.prior_eval_label == 'MISSING_OR_OPPOSITE':
        priority_line = 'Priority: make the transformed object identity, replacement completeness, and core relation unambiguous.'
    elif sample.prior_eval_label == 'CLEAR_DEVIATION':
        priority_line = 'Priority: tighten the core relation, framing, exact count, or visibility that previously drifted.'
    header = (
        'Base image caption:\n'
        f'{sample.base_prompt}\n\n'
        'Counterfactual graph cues (compressed):\n'
        f'{graph_blob or "none"}\n\n'
        'Feedback from the previous weak result:\n'
        f'{feedback_context or "none"}\n\n'
        'Candidate clarification goals:\n'
        f'{hint_lines}\n\n'
    )
    if priority_line:
        header += f'{priority_line}\n\n'
    return header + (
        f'Task: produce up to {variant_count} short clarification suffixes for the same image caption. '
        'Each suffix should target one or two failure points from the previous weak result while preserving the original scene and meaning. '
        'Do not add new objects, new actions, new counts, new camera language, or unrelated background detail. '
        'Do not rewrite the whole caption. Only produce short suffixes that can be appended to the original caption. '
        'Do not mention evaluation, scores, missing, opposite, deviation, or error terms in the suffix itself. '
        'Each suffix should be one sentence, concise, and image-descriptive.\n\n'
        'Return JSON only with this schema:\n'
        '{"variants": ['
        '{"name": "relation_emphasis", "suffix": "The bottle mouth is fused flush into the biceps with no gap, clearly visible in frame.", "hints": ["relation_emphasis", "visibility_emphasis"]}'
        ']}\n\n'
        'Rules:\n'
        '- keep each suffix under 28 words\n'
        '- prefer one or two clarification goals from the candidate list\n'
        '- keep the result usable as a single image caption\n'
        '- no markdown, no commentary, JSON only\n'
    )

def invoke_micro_prompt_llm(
    *,
    sample: BasePromptSample,
    client_factory: OpenAIImageClientFactory,
    limiter: SlidingWindowRateLimiter,
    model_name: str,
    variant_count: int,
    max_output_tokens: int,
    max_retries: int,
) -> list[MicroPromptVariant]:
    request_text = build_micro_prompt_llm_request(
        sample=sample,
        variant_count=variant_count,
    )
    estimated_tokens = estimate_prompt_tokens(request_text) + max_output_tokens
    delay_seconds = 2.0
    normalized_base = normalize_space(sample.base_prompt)
    for attempt in range(1, max_retries + 2):
        try:
            limiter.acquire(estimated_tokens)
            response = client_factory.client().chat.completions.create(
                model=resolve_text_model_name(model_name),
                messages=[
                    {
                        'role': 'system',
                        'content': [
                            {
                                'type': 'text',
                                'text': 'You rewrite image captions conservatively and output JSON only.',
                            }
                        ],
                    },
                    {
                        'role': 'user',
                        'content': [
                            {
                                'type': 'text',
                                'text': request_text,
                            }
                        ],
                    },
                ],
                max_tokens=max_output_tokens,
            )
            payload = extract_json_object(extract_chat_completion_text(response))
            variants_payload = payload.get('variants')
            if not isinstance(variants_payload, list):
                raise ValueError('llm payload missing variants list')
            variants: list[MicroPromptVariant] = []
            seen_prompts: set[str] = set()
            for item in variants_payload:
                if not isinstance(item, dict):
                    continue
                suffix = normalize_space(str(item.get('suffix') or ''))
                if not suffix:
                    continue
                if suffix[-1] not in '.!?':
                    suffix = f'{suffix}.'
                prompt = normalize_space(f'{sample.base_prompt} {suffix}')
                if not prompt or prompt == normalized_base or prompt in seen_prompts:
                    continue
                name = normalize_space(str(item.get('name') or 'llm_clarification')) or 'llm_clarification'
                raw_hints = item.get('hints') if isinstance(item.get('hints'), list) else []
                hints = tuple(
                    normalize_space(str(value))
                    for value in raw_hints
                    if normalize_space(str(value))
                ) or (name,)
                seen_prompts.add(prompt)
                variants.append(
                    MicroPromptVariant(
                        prompt_variant_type=name,
                        prompt=prompt,
                        micro_hints=hints,
                        micro_prompt_source='llm',
                        micro_prompt_model=resolve_text_model_name(model_name),
                    )
                )
                if len(variants) >= variant_count:
                    break
            if not variants:
                raise ValueError('llm returned no usable micro variants')
            return variants[:variant_count]
        except (RateLimitError, APITimeoutError, APIConnectionError, APIError) as exc:
            if attempt > max_retries:
                raise RuntimeError(f'{type(exc).__name__}: {exc}') from exc
            time.sleep(delay_seconds)
            delay_seconds = min(delay_seconds * 2.0, 30.0)
        except Exception:
            if attempt > max_retries:
                raise
            time.sleep(delay_seconds)
            delay_seconds = min(delay_seconds * 2.0, 30.0)
    raise RuntimeError(f'Failed to build micro prompts for {sample.sample_id}')


def load_micro_prompt_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        sample_id = str(row.get('sample_id') or '').strip()
        if sample_id:
            cache[sample_id] = row
    return cache


def cached_micro_variants(
    row: dict[str, Any] | None,
    *,
    requested_source: str,
    requested_model_name: str,
    variant_count: int,
    prior_feedback_signature: str | None,
) -> list[MicroPromptVariant]:
    if not isinstance(row, dict):
        return []
    if str(row.get('requested_source') or '').strip() != requested_source:
        return []
    if requested_source == 'llm' and str(row.get('requested_model_name') or '').strip() != resolve_text_model_name(requested_model_name):
        return []
    cached_variant_count = row.get('requested_variant_count')
    if cached_variant_count is not None:
        try:
            if int(cached_variant_count) != int(variant_count):
                return []
        except (TypeError, ValueError):
            return []
    cached_signature = normalize_space(str(row.get('prior_feedback_signature') or '')) or None
    if cached_signature != (normalize_space(prior_feedback_signature or '') or None):
        return []
    variants_payload = row.get('variants')
    if not isinstance(variants_payload, list):
        return []
    variants: list[MicroPromptVariant] = []
    for item in variants_payload:
        if not isinstance(item, dict):
            continue
        prompt = normalize_space(str(item.get('prompt') or ''))
        if not prompt:
            continue
        hints_payload = item.get('micro_hints') if isinstance(item.get('micro_hints'), list) else []
        hints = tuple(normalize_space(str(value)) for value in hints_payload if normalize_space(str(value)))
        variants.append(
            MicroPromptVariant(
                prompt_variant_type=normalize_space(str(item.get('prompt_variant_type') or 'cached_clarification')) or 'cached_clarification',
                prompt=prompt,
                micro_hints=hints,
                micro_prompt_source=normalize_space(str(item.get('micro_prompt_source') or requested_source)) or requested_source,
                micro_prompt_model=normalize_space(str(item.get('micro_prompt_model') or '')) or None,
            )
        )
        if len(variants) >= variant_count:
            break
    return variants[:variant_count]


def serialize_micro_variants(variants: list[MicroPromptVariant]) -> list[dict[str, Any]]:
    return [
        {
            'prompt_variant_type': item.prompt_variant_type,
            'prompt': item.prompt,
            'micro_hints': list(item.micro_hints),
            'micro_prompt_source': item.micro_prompt_source,
            'micro_prompt_model': item.micro_prompt_model,
        }
        for item in variants
    ]


def build_micro_variants_for_sample(
    sample: BasePromptSample,
    *,
    args: argparse.Namespace,
    llm_client_factory: OpenAIImageClientFactory | None,
    llm_limiter: SlidingWindowRateLimiter | None,
) -> dict[str, Any]:
    if args.micro_prompt_source == 'heuristic':
        variants = build_heuristic_micro_variants(
            sample,
            args.micro_variant_count,
            source_name='heuristic',
        )
        return {
            'sample_id': sample.sample_id,
            'requested_source': 'heuristic',
            'requested_model_name': None,
            'requested_variant_count': args.micro_variant_count,
            'prior_feedback_signature': sample.prior_feedback_signature,
            'status': 'succeeded',
            'variants': serialize_micro_variants(variants),
            'generated_at_unix': time.time(),
        }

    if llm_client_factory is None or llm_limiter is None:
        raise RuntimeError('llm micro prompt generation requested but llm client is unavailable')

    error_text = None
    llm_variants: list[MicroPromptVariant] = []
    try:
        llm_variants = invoke_micro_prompt_llm(
            sample=sample,
            client_factory=llm_client_factory,
            limiter=llm_limiter,
            model_name=args.micro_llm_model,
            variant_count=args.micro_variant_count,
            max_output_tokens=args.micro_llm_max_output_tokens,
            max_retries=args.max_retries,
        )
    except Exception as exc:
        error_text = f'{type(exc).__name__}: {exc}'

    excluded_prompts = {item.prompt for item in llm_variants}
    if len(llm_variants) < args.micro_variant_count:
        llm_variants.extend(
            build_heuristic_micro_variants(
                sample,
                args.micro_variant_count - len(llm_variants),
                source_name='heuristic_fill',
                exclude_prompts=excluded_prompts,
            )
        )

    status = 'succeeded' if error_text is None else 'fallback'
    return {
        'sample_id': sample.sample_id,
        'requested_source': 'llm',
        'requested_model_name': resolve_text_model_name(args.micro_llm_model),
        'requested_variant_count': args.micro_variant_count,
        'prior_feedback_signature': sample.prior_feedback_signature,
        'status': status,
        'error': error_text,
        'variants': serialize_micro_variants(llm_variants[: args.micro_variant_count]),
        'generated_at_unix': time.time(),
    }


def prepare_micro_variant_map(
    samples: list[BasePromptSample],
    *,
    args: argparse.Namespace,
    output_dir: Path,
    api_key: str | None,
    base_url: str | None,
    default_headers: dict[str, str] | None,
) -> tuple[dict[str, list[MicroPromptVariant]], dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_path = output_dir / 'micro_prompt_variants.jsonl'
    variant_map: dict[str, list[MicroPromptVariant]] = {}
    cache = load_micro_prompt_cache(cache_path)
    dry_run_fallback_count = 0
    cached_count = 0
    generated_count = 0
    fallback_count = 0

    if args.micro_variant_count <= 0:
        return variant_map, {
            'mode': 'disabled',
            'cache_path': str(cache_path),
            'cached_count': 0,
            'generated_count': 0,
            'fallback_count': 0,
            'dry_run_fallback_count': 0,
        }

    if args.micro_prompt_source == 'heuristic':
        for sample in samples:
            variant_map[sample.sample_id] = build_heuristic_micro_variants(
                sample,
                args.micro_variant_count,
                source_name='heuristic',
            )
        return variant_map, {
            'mode': 'heuristic',
            'cache_path': str(cache_path),
            'cached_count': 0,
            'generated_count': len(samples),
            'fallback_count': 0,
            'dry_run_fallback_count': 0,
        }

    pending_samples: list[BasePromptSample] = []
    for sample in samples:
        cached = cached_micro_variants(
            cache.get(sample.sample_id),
            requested_source='llm',
            requested_model_name=args.micro_llm_model,
            variant_count=args.micro_variant_count,
            prior_feedback_signature=sample.prior_feedback_signature,
        )
        if cached:
            if len(cached) < args.micro_variant_count:
                cached.extend(
                    build_heuristic_micro_variants(
                        sample,
                        args.micro_variant_count - len(cached),
                        source_name='heuristic_fill',
                        exclude_prompts={item.prompt for item in cached},
                    )
                )
            variant_map[sample.sample_id] = cached[: args.micro_variant_count]
            cached_count += 1
            continue
        if args.dry_run:
            variant_map[sample.sample_id] = build_heuristic_micro_variants(
                sample,
                args.micro_variant_count,
                source_name='heuristic_preview',
            )
            dry_run_fallback_count += 1
            continue
        pending_samples.append(sample)

    if args.dry_run or not pending_samples:
        return variant_map, {
            'mode': 'llm' if not args.dry_run else 'llm_preview_fallback',
            'cache_path': str(cache_path),
            'cached_count': cached_count,
            'generated_count': generated_count,
            'fallback_count': fallback_count,
            'dry_run_fallback_count': dry_run_fallback_count,
            'pending_count': len(pending_samples),
            'requested_model_name': resolve_text_model_name(args.micro_llm_model),
        }

    if not api_key:
        raise RuntimeError('llm micro prompt generation requested but API key is missing')

    text_qpm = args.micro_llm_qpm or args.qpm
    text_tpm = args.micro_llm_tpm or args.tpm
    avg_prompt_tokens = mean_estimated_prompt_tokens([sample.base_prompt for sample in pending_samples]) + args.micro_llm_max_output_tokens
    worker_plan = recommend_workers(
        qpm=text_qpm,
        tpm=text_tpm,
        avg_estimated_tokens=avg_prompt_tokens,
        assumed_latency_seconds=args.assumed_latency_seconds,
        utilization=args.utilization,
    )
    llm_max_workers = args.micro_llm_max_workers or int(worker_plan['recommended_workers'])
    effective_qpm = max(1, int(text_qpm * args.utilization))
    effective_tpm = max(1, int(text_tpm * args.utilization))
    llm_limiter = SlidingWindowRateLimiter(
        request_budget_per_minute=effective_qpm,
        token_budget_per_minute=effective_tpm,
    )
    llm_client_factory = OpenAIImageClientFactory(
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=args.timeout_seconds,
        default_headers=default_headers,
    )

    lock = threading.Lock()
    submitted = 0
    futures: dict[Future[dict[str, Any]], BasePromptSample] = {}

    def submit_sample(executor: ThreadPoolExecutor, sample: BasePromptSample) -> Future[dict[str, Any]]:
        return executor.submit(
            build_micro_variants_for_sample,
            sample,
            args=args,
            llm_client_factory=llm_client_factory,
            llm_limiter=llm_limiter,
        )

    with ThreadPoolExecutor(max_workers=llm_max_workers) as executor:
        while submitted < min(llm_max_workers, len(pending_samples)):
            sample = pending_samples[submitted]
            futures[submit_sample(executor, sample)] = sample
            submitted += 1

        while futures:
            done, _ = wait(set(futures), return_when=FIRST_COMPLETED)
            for future in done:
                sample = futures.pop(future)
                payload = future.result()
                variants = cached_micro_variants(
                    payload,
                    requested_source='llm',
                    requested_model_name=args.micro_llm_model,
                    variant_count=args.micro_variant_count,
                    prior_feedback_signature=sample.prior_feedback_signature,
                )
                with lock:
                    append_jsonl(cache_path, payload)
                variant_map[sample.sample_id] = variants
                generated_count += 1
                if str(payload.get('status') or '') != 'succeeded':
                    fallback_count += 1
                if submitted < len(pending_samples):
                    next_sample = pending_samples[submitted]
                    futures[submit_sample(executor, next_sample)] = next_sample
                    submitted += 1

    return variant_map, {
        'mode': 'llm',
        'cache_path': str(cache_path),
        'cached_count': cached_count,
        'generated_count': generated_count,
        'fallback_count': fallback_count,
        'dry_run_fallback_count': dry_run_fallback_count,
        'pending_count': len(pending_samples),
        'requested_model_name': resolve_text_model_name(args.micro_llm_model),
        'effective_qpm': effective_qpm,
        'effective_tpm': effective_tpm,
        'selected_max_workers': llm_max_workers,
        'worker_plan': worker_plan,
    }


def expand_generation_tasks(
    samples: list[BasePromptSample],
    *,
    exact_repeats: int,
    micro_variant_count: int,
    micro_variant_map: dict[str, list[MicroPromptVariant]],
) -> list[GenerationTask]:
    tasks: list[GenerationTask] = []
    for sample in samples:
        variant_index = 0
        for repeat_index in range(max(0, exact_repeats)):
            generation_id = f'{sample.sample_id}__exact_{repeat_index:02d}'
            tasks.append(
                GenerationTask(
                    sample_id=sample.sample_id,
                    prompt=sample.base_prompt,
                    attempt_id=sample.attempt_id,
                    generation_id=generation_id,
                    variant_index=variant_index,
                    rollout_strategy='exact_repeat',
                    prompt_variant_type='base',
                    base_prompt=sample.base_prompt,
                    micro_hints=(),
                    micro_prompt_source='base',
                    micro_prompt_model=None,
                    prior_eval_label=sample.prior_eval_label,
                    prior_feedback_signature=sample.prior_feedback_signature,
                )
            )
            variant_index += 1

        for micro_index, variant in enumerate(micro_variant_map.get(sample.sample_id, [])[:micro_variant_count]):
            generation_id = f'{sample.sample_id}__micro_{micro_index:02d}'
            tasks.append(
                GenerationTask(
                    sample_id=sample.sample_id,
                    prompt=variant.prompt,
                    attempt_id=sample.attempt_id,
                    generation_id=generation_id,
                    variant_index=variant_index,
                    rollout_strategy='micro_prompt',
                    prompt_variant_type=variant.prompt_variant_type,
                    base_prompt=sample.base_prompt,
                    micro_hints=variant.micro_hints,
                    micro_prompt_source=variant.micro_prompt_source,
                    micro_prompt_model=variant.micro_prompt_model,
                    prior_eval_label=sample.prior_eval_label,
                    prior_feedback_signature=sample.prior_feedback_signature,
                )
            )
            variant_index += 1
    return tasks


def summarize_tasks(tasks: list[GenerationTask]) -> dict[str, float]:
    if not tasks:
        return {
            'count': 0.0,
            'avg_chars': 0.0,
            'avg_estimated_tokens': 0.0,
            'max_estimated_tokens': 0.0,
        }
    char_counts = [len(task.prompt) for task in tasks]
    token_counts = [estimate_prompt_tokens(task.prompt) for task in tasks]
    return {
        'count': float(len(tasks)),
        'avg_chars': sum(char_counts) / len(char_counts),
        'avg_estimated_tokens': sum(token_counts) / len(token_counts),
        'max_estimated_tokens': float(max(token_counts)),
    }


def mean_estimated_prompt_tokens(prompts: list[str]) -> float:
    if not prompts:
        return 0.0
    estimates = [estimate_prompt_tokens(prompt) for prompt in prompts]
    return sum(estimates) / len(estimates)


def main() -> None:
    args = parse_args()
    if args.exact_repeats < 0 or args.micro_variant_count < 0:
        raise ValueError('repeat counts must be non-negative')

    api_key, base_url, default_headers, auth_source = resolve_api_config(args)
    if not api_key and not args.dry_run:
        raise RuntimeError(
            f'Missing API key: expected env var {args.api_key_env}. '
            'Export it before running this batch generator.'
        )

    input_path = Path(args.input_jsonl)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    success_path = output_dir / 'generated_images.jsonl'
    failure_path = output_dir / 'failed_images.jsonl'
    state_path = output_dir / 'batch_state.json'

    samples = load_base_prompt_samples(input_path, max_images=args.max_images)
    micro_variant_map, micro_prompt_plan = prepare_micro_variant_map(
        samples,
        args=args,
        output_dir=output_dir,
        api_key=api_key,
        base_url=base_url,
        default_headers=default_headers,
    )
    tasks = expand_generation_tasks(
        samples,
        exact_repeats=args.exact_repeats,
        micro_variant_count=args.micro_variant_count,
        micro_variant_map=micro_variant_map,
    )
    task_summary = summarize_tasks(tasks)
    worker_plan = recommend_workers(
        qpm=args.qpm,
        tpm=args.tpm,
        avg_estimated_tokens=task_summary['avg_estimated_tokens'],
        assumed_latency_seconds=args.assumed_latency_seconds,
        utilization=args.utilization,
    )
    effective_qpm = max(1, int(args.qpm * args.utilization))
    effective_tpm = max(1, int(args.tpm * args.utilization))
    max_workers = args.max_workers or int(worker_plan['recommended_workers'])

    completed_success_rows = read_jsonl(success_path) if args.resume else []
    completed_failure_rows = read_jsonl(failure_path) if args.resume else []
    completed_generation_ids = {
        str(row.get('generation_id') or row.get('sample_id') or '')
        for row in completed_success_rows
        if row.get('status') == 'succeeded'
    }
    pending_tasks = [task for task in tasks if task.generation_id not in completed_generation_ids]

    plan = {
        'input_jsonl': str(input_path),
        'output_dir': str(output_dir),
        'model': args.model,
        'sample_count': len(samples),
        'task_count': len(tasks),
        'pending_count': len(pending_tasks),
        'exact_repeats': args.exact_repeats,
        'micro_variant_count': args.micro_variant_count,
        'micro_prompt_source': args.micro_prompt_source,
        'micro_prompt_plan': micro_prompt_plan,
        'task_summary': task_summary,
        'rate_limits': {
            'qpm': args.qpm,
            'tpm': args.tpm,
            'effective_qpm': effective_qpm,
            'effective_tpm': effective_tpm,
            'assumed_latency_seconds': args.assumed_latency_seconds,
            'utilization': args.utilization,
        },
        'worker_plan': worker_plan,
        'selected_max_workers': max_workers,
        'image_options': {
            'size': args.size,
            'quality': args.quality,
            'output_format': args.output_format,
            'output_compression': args.output_compression,
            'moderation': args.moderation,
            'background': args.background,
        },
        'resume': args.resume,
        'existing_successes': len(completed_success_rows),
        'existing_failures': len(completed_failure_rows),
        'resolved_base_url': base_url,
        'auth_source': auth_source,
        'started_at_unix': time.time(),
        'preview_tasks': [
            {
                'generation_id': task.generation_id,
                'sample_id': task.sample_id,
                'rollout_strategy': task.rollout_strategy,
                'prompt_variant_type': task.prompt_variant_type,
                'variant_index': task.variant_index,
                'micro_prompt_source': task.micro_prompt_source,
                'micro_prompt_model': task.micro_prompt_model,
                'prior_eval_label': task.prior_eval_label,
                'prior_feedback_signature': task.prior_feedback_signature,
                'generation_prompt': task.prompt,
            }
            for task in tasks[: min(8, len(tasks))]
        ],
    }
    write_json(state_path, plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)

    if args.dry_run:
        return

    limiter = SlidingWindowRateLimiter(
        request_budget_per_minute=effective_qpm,
        token_budget_per_minute=effective_tpm,
    )
    client_factory = OpenAIImageClientFactory(
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=args.timeout_seconds,
        default_headers=default_headers,
    )

    lock = threading.Lock()
    submitted = 0
    completed = 0
    succeeded = len(completed_success_rows)
    failed = len(completed_failure_rows)
    started = time.time()
    futures: dict[Future[dict[str, Any]], GenerationTask] = {}

    def submit_task(executor: ThreadPoolExecutor, task: GenerationTask) -> Future[dict[str, Any]]:
        estimated_tokens = estimate_prompt_tokens(task.prompt)

        def _task() -> dict[str, Any]:
            limiter.acquire(estimated_tokens)
            image_bytes, meta = invoke_image_generation(
                sample=task,
                client_factory=client_factory,
                model=args.model,
                size=args.size,
                quality=args.quality,
                output_format=args.output_format,
                output_compression=args.output_compression,
                moderation=args.moderation,
                background=args.background,
                max_retries=args.max_retries,
            )
            image_path = save_image_bytes(
                image_bytes,
                output_dir=output_dir,
                sample_id=task.generation_id,
                output_format=args.output_format,
            )
            return {
                'sample_id': task.sample_id,
                'attempt_id': task.attempt_id,
                'generation_id': task.generation_id,
                'variant_index': task.variant_index,
                'rollout_strategy': task.rollout_strategy,
                'prompt_variant_type': task.prompt_variant_type,
                'micro_hints': list(task.micro_hints),
                'micro_prompt_source': task.micro_prompt_source,
                'micro_prompt_model': task.micro_prompt_model,
                'prior_eval_label': task.prior_eval_label,
                'prior_feedback_signature': task.prior_feedback_signature,
                'status': 'succeeded',
                'prompt': task.prompt,
                'generation_prompt': task.prompt,
                'base_prompt': task.base_prompt,
                'image_path': str(image_path),
                'estimated_input_tokens': estimated_tokens,
                'model': args.model,
                'size': args.size,
                'quality': args.quality,
                'output_format': args.output_format,
                'output_compression': args.output_compression,
                'moderation': args.moderation,
                'background': args.background,
                **meta,
            }

        return executor.submit(_task)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        while submitted < min(max_workers, len(pending_tasks)):
            task = pending_tasks[submitted]
            futures[submit_task(executor, task)] = task
            submitted += 1

        while futures:
            done, _ = wait(set(futures), return_when=FIRST_COMPLETED)
            for future in done:
                task = futures.pop(future)
                completed += 1
                try:
                    payload = future.result()
                    with lock:
                        append_jsonl(success_path, payload)
                        succeeded += 1
                    print(
                        f'[progress] submitted={submitted} completed={completed} '
                        f'succeeded={succeeded} failed={failed} generation={task.generation_id}',
                        flush=True,
                    )
                except Exception as exc:
                    failure_payload = {
                        'sample_id': task.sample_id,
                        'attempt_id': task.attempt_id,
                        'generation_id': task.generation_id,
                        'variant_index': task.variant_index,
                        'rollout_strategy': task.rollout_strategy,
                        'prompt_variant_type': task.prompt_variant_type,
                        'micro_hints': list(task.micro_hints),
                        'micro_prompt_source': task.micro_prompt_source,
                        'micro_prompt_model': task.micro_prompt_model,
                        'prior_eval_label': task.prior_eval_label,
                        'prior_feedback_signature': task.prior_feedback_signature,
                        'status': 'failed',
                        'prompt': task.prompt,
                        'generation_prompt': task.prompt,
                        'base_prompt': task.base_prompt,
                        'model': args.model,
                        'error': f'{type(exc).__name__}: {exc}',
                    }
                    with lock:
                        append_jsonl(failure_path, failure_payload)
                        failed += 1
                    print(
                        f'[progress] submitted={submitted} completed={completed} '
                        f'succeeded={succeeded} failed={failed} generation={task.generation_id} failed_now',
                        flush=True,
                    )
                if submitted < len(pending_tasks):
                    next_task = pending_tasks[submitted]
                    futures[submit_task(executor, next_task)] = next_task
                    submitted += 1
                write_json(
                    state_path,
                    {
                        **plan,
                        'submitted': submitted,
                        'completed': completed,
                        'succeeded': succeeded,
                        'failed': failed,
                        'elapsed_seconds': time.time() - started,
                        'updated_at_unix': time.time(),
                    },
                )

    write_json(
        state_path,
        {
            **plan,
            'submitted': submitted,
            'completed': completed,
            'succeeded': succeeded,
            'failed': failed,
            'elapsed_seconds': time.time() - started,
            'finished_at_unix': time.time(),
        },
    )


if __name__ == '__main__':
    main()
