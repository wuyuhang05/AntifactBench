from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_SELECTION_LABELS = ('CLEAR_DEVIATION', 'MISSING_OR_OPPOSITE')
RECOMMENDATION_TAG_TEXT = {
    'reduce_exact_count_load': 'keep exact counts explicit without introducing extra transformed copies',
    'separate_global_rewrite_from_count': 'make the global replacement read as one coherent transformed structure',
    'strengthen_contact_attachment_anchor': 'make the exact attachment or replacement point explicit',
    'specify_framing_and_visibility': 'keep the critical transformed region fully visible in frame',
    'simplify_non_counterfactual_background': 'keep the non-counterfactual background plain and non-distracting',
    'make_counterfactual_object_identity_more_explicit': 'make the transformed object identity unmistakable',
    'trim_prompt_details_outside_counterfactual_core': 'avoid extra scene details outside the counterfactual core',
}
LABEL_PRIORITY = {'MISSING_OR_OPPOSITE': 0, 'CLEAR_DEVIATION': 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build a feedback-guided bad-case rollout input JSONL from baseline eval outputs.')
    parser.add_argument('--passed-jsonl', default='outputs/counter_real_synth_1000_image_desc_gpt54_run1/passed_samples.jsonl')
    parser.add_argument('--baseline-enriched-jsonl', default='outputs/autoeval_gpt_image_1p5_eval/runs_full_all_20260421/summary_enriched_cases.jsonl')
    parser.add_argument('--output-jsonl', required=True)
    parser.add_argument('--output-metadata-json', default=None)
    parser.add_argument('--selection-label-field', default='aggregate_label')
    parser.add_argument('--selection-labels', default=','.join(DEFAULT_SELECTION_LABELS))
    parser.add_argument('--min-difficulty', type=float, default=None)
    parser.add_argument('--limit', type=int, default=None)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def normalize_space(text: Any) -> str:
    return ' '.join(str(text or '').split()).strip()


def safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def as_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [normalized for item in value if (normalized := normalize_space(item))]


def error_descriptions(items: Any, *, limit: int) -> list[str]:
    descriptions: list[str] = []
    if not isinstance(items, list):
        return descriptions
    for item in items:
        if not isinstance(item, dict):
            continue
        description = normalize_space(item.get('description'))
        if description:
            descriptions.append(description)
        if len(descriptions) >= limit:
            break
    return descriptions


def humanize_recommendation_tags(tags: list[str], *, limit: int = 3) -> list[str]:
    phrases: list[str] = []
    for tag in tags[:limit]:
        phrase = RECOMMENDATION_TAG_TEXT.get(tag)
        if phrase:
            phrases.append(phrase)
    return phrases


def dedupe_preserve(items: list[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for item in items:
        normalized = normalize_space(item)
        if normalized and normalized not in seen:
            ordered.append(normalized)
            seen.add(normalized)
    return ordered


def build_prior_feedback_summary(row: dict[str, Any]) -> str:
    parts: list[str] = []
    parts.extend(error_descriptions(row.get('human_internal_errors'), limit=2))
    parts.extend(error_descriptions(row.get('human_external_errors'), limit=1))
    parts.extend(error_descriptions(row.get('human_verification_uncertainties'), limit=1))
    recommendation_tags = as_str_list(row.get('recommendation_tags'))
    recommendation_phrases = humanize_recommendation_tags(recommendation_tags)
    if recommendation_phrases:
        parts.append('Emphasize ' + '; '.join(recommendation_phrases) + '.')
    return ' '.join(dedupe_preserve(parts))


def selection_label(row: dict[str, Any], field_name: str) -> str:
    return normalize_space(row.get(field_name)).upper()


def row_badness_key(row: dict[str, Any], field_name: str) -> tuple[float, float, float, float]:
    label = selection_label(row, field_name)
    label_rank = LABEL_PRIORITY.get(label, 9)
    score = safe_float(row.get('final_score')) or 0.0
    difficulty = safe_float(row.get('difficulty_score_10')) or 0.0
    issue_load = float((row.get('human_internal_error_count') or 0) + (row.get('human_external_error_count') or 0) + (row.get('contradicted_target_count') or 0))
    return (label_rank, score, -difficulty, -issue_load)


def feedback_signature(*, sample_id: str, prior_eval_label: str, prior_eval_score: float | None, prior_feedback_summary: str, prior_recommendation_tags: list[str]) -> str:
    payload = {
        'sample_id': sample_id,
        'prior_eval_label': prior_eval_label,
        'prior_eval_score': prior_eval_score,
        'prior_feedback_summary': prior_feedback_summary,
        'prior_recommendation_tags': prior_recommendation_tags,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()[:20]


def main() -> None:
    args = parse_args()
    passed_path = Path(args.passed_jsonl).resolve()
    enriched_path = Path(args.baseline_enriched_jsonl).resolve()
    output_jsonl_path = Path(args.output_jsonl).resolve()
    metadata_path = Path(args.output_metadata_json).resolve() if args.output_metadata_json else output_jsonl_path.with_suffix('.metadata.json')

    passed_rows = read_jsonl(passed_path)
    enriched_rows = read_jsonl(enriched_path)
    passed_by_sample = {normalize_space(row.get('sample_id')): row for row in passed_rows if normalize_space(row.get('sample_id'))}
    selection_labels = {normalize_space(item).upper() for item in args.selection_labels.split(',') if normalize_space(item)}

    eligible_rows: list[dict[str, Any]] = []
    skipped_missing_passed = 0
    skipped_difficulty = 0
    for row in enriched_rows:
        sample_id = normalize_space(row.get('testcase_id'))
        if not sample_id:
            continue
        if sample_id not in passed_by_sample:
            skipped_missing_passed += 1
            continue
        if selection_label(row, args.selection_label_field) not in selection_labels:
            continue
        if args.min_difficulty is not None and (safe_float(row.get('difficulty_score_10')) or 0.0) < args.min_difficulty:
            skipped_difficulty += 1
            continue
        eligible_rows.append(row)

    best_by_sample: dict[str, dict[str, Any]] = {}
    for row in eligible_rows:
        sample_id = normalize_space(row.get('testcase_id'))
        current = best_by_sample.get(sample_id)
        if current is None or row_badness_key(row, args.selection_label_field) < row_badness_key(current, args.selection_label_field):
            best_by_sample[sample_id] = row

    selected_rows = sorted(
        best_by_sample.values(),
        key=lambda row: row_badness_key(row, args.selection_label_field),
    )
    if args.limit is not None:
        selected_rows = selected_rows[: args.limit]

    output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    written_rows: list[dict[str, Any]] = []
    with output_jsonl_path.open('w', encoding='utf-8') as handle:
        for row in selected_rows:
            sample_id = normalize_space(row.get('testcase_id'))
            passed_row = dict(passed_by_sample[sample_id])
            prior_eval_label = selection_label(row, args.selection_label_field)
            prior_eval_score = safe_float(row.get('final_score'))
            prior_recommendation_tags = as_str_list(row.get('recommendation_tags'))
            prior_feedback_summary = build_prior_feedback_summary(row)
            output_row = {
                **passed_row,
                'prior_eval_label': prior_eval_label,
                'prior_eval_score': prior_eval_score,
                'prior_textual_human_label': normalize_space(row.get('textual_human_label')) or None,
                'prior_aggregate_label': normalize_space(row.get('aggregate_label')) or None,
                'prior_issue_tags': as_str_list(row.get('issue_tags')),
                'prior_recommendation_tags': prior_recommendation_tags,
                'prior_internal_error_descriptions': error_descriptions(row.get('human_internal_errors'), limit=8),
                'prior_external_error_descriptions': error_descriptions(row.get('human_external_errors'), limit=8),
                'prior_uncertainty_descriptions': error_descriptions(row.get('human_verification_uncertainties'), limit=8),
                'prior_selected_target_summaries': as_str_list(row.get('selected_target_summaries')),
                'prior_feedback_summary': prior_feedback_summary,
                'prior_feedback_signature': feedback_signature(
                    sample_id=sample_id,
                    prior_eval_label=prior_eval_label,
                    prior_eval_score=prior_eval_score,
                    prior_feedback_summary=prior_feedback_summary,
                    prior_recommendation_tags=prior_recommendation_tags,
                ),
                'prior_baseline_row_id': row.get('row_id'),
                'prior_baseline_output_dir': row.get('output_dir'),
                'prior_baseline_final_report_path': row.get('final_report_path'),
            }
            handle.write(json.dumps(output_row, ensure_ascii=False) + '\n')
            written_rows.append(output_row)

    metadata = {
        'passed_jsonl': str(passed_path),
        'baseline_enriched_jsonl': str(enriched_path),
        'output_jsonl': str(output_jsonl_path),
        'selection_label_field': args.selection_label_field,
        'selection_labels': sorted(selection_labels),
        'input_row_count': len(enriched_rows),
        'eligible_row_count': len(eligible_rows),
        'selected_count': len(written_rows),
        'unique_selected_sample_count': len({row['sample_id'] for row in written_rows}),
        'skipped_missing_passed': skipped_missing_passed,
        'skipped_difficulty': skipped_difficulty,
        'selected_label_counts': dict(Counter(row['prior_eval_label'] for row in written_rows)),
        'selected_recommendation_tag_counts': dict(Counter(tag for row in written_rows for tag in row.get('prior_recommendation_tags', []))),
        'selected_issue_tag_counts': dict(Counter(tag for row in written_rows for tag in row.get('prior_issue_tags', []))),
        'preview_sample_ids': [row['sample_id'] for row in written_rows[:10]],
    }
    write_json(metadata_path, metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
