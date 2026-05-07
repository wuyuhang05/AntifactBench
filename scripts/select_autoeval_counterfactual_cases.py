from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


TYPE_WEIGHT = {
    'counterfactual_focal': 2.0,
    'key_relation': 1.9,
    'exact_count': 1.7,
    'main_subject': 1.5,
    'global_composition': 1.0,
    'supporting_detail': 0.7,
}
PRIORITY_WEIGHT = {'critical': 1.0, 'high': 0.7, 'medium': 0.4, 'low': 0.1}
FOCALITY_WEIGHT = {'focal': 0.5, 'supporting': 0.1}
ROLE_WEIGHT = {'core': 0.5, 'disambiguation': 0.3, 'supporting': 0.1}
SCOPE_WEIGHT = {'global': 0.6, 'anchored': 0.45, 'local': 0.3, 'text': 0.45}
MODE_WEIGHT = {'geometry': 0.6, 'depth': 0.6, 'text': 0.5, 'semantic': 0.2}
EXACTNESS_WEIGHT = {'strict': 0.7, 'moderate': 0.35, 'broad': 0.1}
STAGE1_WEIGHT = {'supported': 0.0, 'suspicious': 0.25, 'uncertain': 0.15}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Enrich AutoEval summary.json for case selection and failure mining.')
    parser.add_argument('--summary-json', required=True)
    parser.add_argument('--benchmark-jsonl', default=None)
    parser.add_argument('--output-prefix', default=None, help='Defaults to summary_json stem under same directory.')
    parser.add_argument('--selection-threshold', type=float, default=0.55)
    parser.add_argument('--hard-difficulty-threshold', type=float, default=7.0)
    parser.add_argument('--bad-score-threshold', type=float, default=None, help='Defaults to --selection-threshold.')
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def target_difficulty(target: dict[str, Any]) -> float:
    total = 1.0
    total += TYPE_WEIGHT.get(str(target.get('target_type', '')).strip().lower(), 0.8)
    total += PRIORITY_WEIGHT.get(str(target.get('priority', '')).strip().lower(), 0.4)
    total += FOCALITY_WEIGHT.get(str(target.get('focality', '')).strip().lower(), 0.1)
    total += ROLE_WEIGHT.get(str(target.get('evidence_role', '')).strip().lower(), 0.1)
    total += SCOPE_WEIGHT.get(str(target.get('verification_scope', '')).strip().lower(), 0.2)
    total += MODE_WEIGHT.get(str(target.get('verification_mode', '')).strip().lower(), 0.2)
    total += EXACTNESS_WEIGHT.get(str(target.get('exactness_level', '')).strip().lower(), 0.2)
    total += STAGE1_WEIGHT.get(str(target.get('stage1_status', '')).strip().lower(), 0.0)
    if str(target.get('polarity', '')).strip().upper() in {'OOD', 'ANTIFACT'}:
        total += 0.5
    if bool(target.get('strict_needed')):
        total += 0.3
    return total


def case_difficulty(selected_targets: list[dict[str, Any]], scene_graph: dict[str, Any] | None = None) -> tuple[float, dict[str, Any]]:
    scores = sorted((target_difficulty(item) for item in selected_targets), reverse=True)
    if not scores:
        return 1.0, {'target_difficulty_scores': [], 'ood_target_count': 0}
    top = scores[:3]
    raw = sum(top) / len(top) + 0.12 * max(0, len(selected_targets) - 1)
    if scene_graph:
        ood_nodes = sum(1 for node in scene_graph.get('nodes', []) if str(node.get('polarity', '')).upper() in {'OOD', 'ANTIFACT'})
        ood_edges = sum(1 for edge in scene_graph.get('edges', []) if str(edge.get('polarity', '')).upper() in {'OOD', 'ANTIFACT'})
        raw += min(1.0, 0.08 * (ood_nodes + ood_edges))
    difficulty_10 = max(1.0, min(10.0, round(raw * 1.45, 2)))
    return difficulty_10, {
        'target_difficulty_scores': [round(item, 3) for item in scores],
        'ood_target_count': sum(1 for target in selected_targets if str(target.get('polarity', '')).upper() in {'OOD', 'ANTIFACT'}),
    }


def load_caption_map(path: Path | None) -> dict[tuple[str, int], dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    rows = read_jsonl(path)
    return {(str(row.get('testcase_id') or ''), int(row.get('id') or 0)): row for row in rows}


def issue_counts(items: list[dict[str, Any]]) -> Counter:
    counts: Counter[str] = Counter()
    for item in items:
        if not isinstance(item, dict):
            continue
        target = str(item.get('target', '')).strip().upper()
        severity = str(item.get('severity', '')).strip().upper()
        error_type = str(item.get('type', '')).strip().upper()
        if target:
            counts[f'target:{target}'] += 1
        if severity:
            counts[f'severity:{severity}'] += 1
        if error_type:
            counts[f'type:{error_type}'] += 1
    return counts


def classify_bucket(*, final_score: float, difficulty: float, human_label: str, internal_count: int, external_count: int, contradicted_count: int, threshold: float) -> str:
    if difficulty >= 7.0 and final_score >= 0.8 and external_count == 0 and internal_count == 0:
        return 'hard_good'
    if difficulty >= 7.0 and (final_score < threshold or human_label in {'CLEAR_DEVIATION', 'MISSING_OR_OPPOSITE'}):
        return 'hard_bad'
    if abs(final_score - threshold) <= 0.1 or human_label == 'SLIGHT_DEVIATION':
        return 'borderline'
    if internal_count > 0 or external_count > 0 or contradicted_count > 0:
        return 'interesting_issue'
    if difficulty <= 4.0 and final_score >= 0.85:
        return 'easy_good'
    return 'other'


def top_issue_tags(internal_counts: Counter[str], external_counts: Counter[str]) -> list[str]:
    merged = internal_counts + external_counts
    return [name for name, _ in merged.most_common(6)]


def count_by(items: list[dict[str, Any]], field: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for item in items:
        if not isinstance(item, dict):
            continue
        value = str(item.get(field, '')).strip()
        if value:
            counts[value] += 1
    return counts


def infer_recommendation_tags(
    *,
    selected_targets: list[dict[str, Any]],
    internal_errors: list[dict[str, Any]],
    external_errors: list[dict[str, Any]],
    uncertainties: list[dict[str, Any]],
) -> list[str]:
    tags: list[str] = []
    target_types = {str(item.get('target_type', '')).strip().lower() for item in selected_targets if isinstance(item, dict)}
    scopes = {str(item.get('verification_scope', '')).strip().lower() for item in selected_targets if isinstance(item, dict)}
    polarities = {str(item.get('polarity', '')).strip().upper() for item in selected_targets if isinstance(item, dict)}
    issue_targets = {str(item.get('target', '')).strip().upper() for item in internal_errors + external_errors if isinstance(item, dict)}
    issue_types = {str(item.get('type', '')).strip().upper() for item in internal_errors + external_errors if isinstance(item, dict)}
    uncertainty_targets = {str(item.get('target', '')).strip().upper() for item in uncertainties if isinstance(item, dict)}

    if 'NUMBER' in issue_targets or 'exact_count' in target_types:
        tags.append('reduce_exact_count_load')
    if 'LOGIC' in issue_targets or (('OOD' in polarities or 'ANTIFACT' in polarities) and 'global' in scopes):
        tags.append('separate_global_rewrite_from_count')
    if 'RELATION' in issue_targets or 'key_relation' in target_types:
        tags.append('strengthen_contact_attachment_anchor')
    if 'BG' in issue_targets or 'BG' in uncertainty_targets or 'global_composition' in target_types:
        tags.append('simplify_non_counterfactual_background')
    if 'MAINOBJ' in uncertainty_targets or 'RELATION' in uncertainty_targets:
        tags.append('specify_framing_and_visibility')
    if 'WRONG' in issue_types and ('OOD' in polarities or 'ANTIFACT' in polarities):
        tags.append('make_counterfactual_object_identity_more_explicit')
    if external_errors:
        tags.append('trim_prompt_details_outside_counterfactual_core')

    ordered: list[str] = []
    seen: set[str] = set()
    for tag in tags:
        if tag and tag not in seen:
            ordered.append(tag)
            seen.add(tag)
    return ordered


def bad_case_sort_key(row: dict[str, Any]) -> tuple[float, float, float, int]:
    issue_load = float(row['human_internal_error_count'] + row['human_external_error_count'] + row['contradicted_target_count'])
    badness = row['difficulty_score_10'] * (1.0 - row['final_score']) + 0.35 * issue_load
    return (-badness, -row['difficulty_score_10'], row['final_score'], -row['selected_target_count'])


def counter_to_sorted_dict(counter: Counter[str], *, top_k: int | None = None) -> dict[str, int]:
    items = counter.most_common(top_k)
    return {key: int(value) for key, value in items}


def issue_field_counter(rows: list[dict[str, Any]], field_name: str) -> Counter[str]:
    counter: Counter[str] = Counter()
    for row in rows:
        for item in row.get(field_name, []):
            if not isinstance(item, dict):
                continue
            if field_name.endswith('errors'):
                for field in ('target', 'severity', 'type'):
                    value = str(item.get(field, '')).strip().upper()
                    if value:
                        counter[f'{field}:{value}'] += 1
            else:
                value = str(item.get('target', '')).strip().upper()
                if value:
                    counter[value] += 1
    return counter


def write_markdown_report(path: Path, payload: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append('# Prompt Failure Mining Report')
    lines.append('')
    lines.append('## Summary')
    lines.append('')
    lines.append(f"- total_cases: {payload['total_cases']}")
    lines.append(f"- bad_hard_cases: {payload['bad_hard_case_count']}")
    lines.append(f"- hard_threshold: {payload['hard_difficulty_threshold']}")
    lines.append(f"- bad_score_threshold: {payload['bad_score_threshold']}")
    lines.append('')
    lines.append('## Top Failure Signals')
    lines.append('')
    sections = [
        ('recommendation_tags', payload['recommendation_tag_counts']),
        ('issue_targets', payload['issue_target_counts']),
        ('issue_types', payload['issue_type_counts']),
        ('issue_severities', payload['issue_severity_counts']),
        ('target_types', payload['selected_target_type_counts']),
        ('verification_modes', payload['selected_verification_mode_counts']),
    ]
    for title, values in sections:
        lines.append(f'### {title}')
        lines.append('')
        if values:
            for key, value in values.items():
                lines.append(f'- {key}: {value}')
        else:
            lines.append('- none')
        lines.append('')
    lines.append('## Top Bad Hard Cases')
    lines.append('')
    for item in payload['top_bad_hard_cases']:
        lines.append(
            f"- {item['testcase_id']}: score={item['final_score']}, difficulty={item['difficulty_score_10']}, "
            f"label={item['textual_human_label']}, recs={', '.join(item['recommendation_tags']) or 'none'}"
        )
        lines.append(f"  - caption: {item['caption']}")
        lines.append(f"  - issues: {', '.join(item['issue_tags']) or 'none'}")
        lines.append(f"  - targets: {', '.join(item['selected_target_summaries']) or 'none'}")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary_json).resolve()
    summary_payload = read_json(summary_path)
    benchmark_map = load_caption_map(Path(args.benchmark_jsonl).resolve() if args.benchmark_jsonl else None)
    prefix = Path(args.output_prefix) if args.output_prefix else summary_path.with_suffix('')
    enriched_jsonl = prefix.with_name(prefix.name + '_enriched_cases.jsonl')
    enriched_csv = prefix.with_name(prefix.name + '_enriched_cases.csv')
    selection_json = prefix.with_name(prefix.name + '_selection_views.json')
    prompt_failure_summary_json = prefix.with_name(prefix.name + '_prompt_failure_summary.json')
    prompt_failure_report_md = prefix.with_name(prefix.name + '_prompt_failure_report.md')
    bad_score_threshold = args.bad_score_threshold if args.bad_score_threshold is not None else args.selection_threshold

    enriched_rows: list[dict[str, Any]] = []
    for record in summary_payload.get('records', []):
        case_dir = Path(str(record.get('output_dir') or '')).resolve()
        final_report_path = case_dir / 'final_report.json'
        stage1_targets_path = case_dir / 'stage1_targets.json'
        final_report = read_json(final_report_path) if final_report_path.exists() else {}
        stage1_targets_payload = read_json(stage1_targets_path) if stage1_targets_path.exists() else {}
        selected_targets = stage1_targets_payload.get('selected_targets', []) if isinstance(stage1_targets_payload.get('selected_targets', []), list) else []
        if not selected_targets and isinstance(final_report.get('selected_targets'), list):
            selected_targets = list(final_report.get('selected_targets') or [])
        scene_graph_path_value = (final_report.get('metadata') or {}).get('scene_graph_path')
        scene_graph_payload = None
        if scene_graph_path_value:
            candidate = Path(str(scene_graph_path_value)).resolve()
            if candidate.exists():
                scene_graph_payload = read_json(candidate)
        fallback_scene_graph = case_dir / 'scene_graph.json'
        if scene_graph_payload is None and fallback_scene_graph.exists():
            scene_graph_payload = read_json(fallback_scene_graph)
        difficulty, difficulty_meta = case_difficulty(selected_targets, scene_graph=scene_graph_payload)
        target_results = final_report.get('stage2_target_results', []) if isinstance(final_report.get('stage2_target_results', []), list) else []
        status_counts = Counter(str(item.get('final_status', '')).strip().lower() for item in target_results if isinstance(item, dict))
        internal_errors = list(record.get('textual_adjudication_human_prompt_internal_errors') or [])
        external_errors = list(record.get('textual_adjudication_human_prompt_external_errors') or [])
        uncertainties = list(record.get('textual_adjudication_human_verification_uncertainties') or [])
        internal_counts = issue_counts(internal_errors)
        external_counts = issue_counts(external_errors)
        human_label = str(record.get('textual_adjudication_human_label') or '').strip().upper()
        final_score = float(record.get('final_score') or 0.0)
        contradicted_count = int(status_counts.get('contradicted', 0))
        recommendation_tags = infer_recommendation_tags(
            selected_targets=selected_targets,
            internal_errors=internal_errors,
            external_errors=external_errors,
            uncertainties=uncertainties,
        )
        row_key = (str(record.get('testcase_id') or ''), int(record.get('row_id') or 0))
        benchmark_row = benchmark_map.get(row_key, {})
        target_type_counts = count_by(selected_targets, 'target_type')
        verification_mode_counts = count_by(selected_targets, 'verification_mode')
        verification_scope_counts = count_by(selected_targets, 'verification_scope')
        polarity_counts = count_by(selected_targets, 'polarity')
        prior_metadata = {
            key: benchmark_row.get(key)
            for key in benchmark_row
            if isinstance(key, str) and key.startswith('prior_')
        }
        enriched = {
            'row_id': int(record.get('row_id') or 0),
            'testcase_id': str(record.get('testcase_id') or ''),
            'generation_id': benchmark_row.get('generation_id', ''),
            'variant_index': benchmark_row.get('variant_index'),
            'rollout_strategy': benchmark_row.get('rollout_strategy'),
            'prompt_variant_type': benchmark_row.get('prompt_variant_type'),
            'caption': benchmark_row.get('caption', ''),
            'base_prompt': benchmark_row.get('base_prompt', benchmark_row.get('caption', '')),
            'generation_prompt': benchmark_row.get('generation_prompt', benchmark_row.get('caption', '')),
            'micro_hints': list(benchmark_row.get('micro_hints') or []),
            'model': record.get('model'),
            'img_path': record.get('img_path'),
            'output_dir': str(case_dir),
            'final_report_path': str(final_report_path),
            'final_score': round(final_score, 4),
            'summary_verdict': record.get('summary_verdict'),
            'aggregate_label': record.get('aggregate_label'),
            'textual_human_label': human_label,
            'textual_strict_label': record.get('textual_adjudication_strict_label'),
            'difficulty_score_10': difficulty,
            'selected_target_count': len(selected_targets),
            'ood_target_count': difficulty_meta['ood_target_count'],
            'contradicted_target_count': contradicted_count,
            'uncertain_target_count': int(status_counts.get('uncertain', 0)),
            'partially_supported_target_count': int(status_counts.get('partially_supported', 0)),
            'supported_target_count': int(status_counts.get('supported', 0)),
            'human_internal_error_count': len(internal_errors),
            'human_external_error_count': len(external_errors),
            'issue_tags': top_issue_tags(internal_counts, external_counts),
            'recommendation_tags': recommendation_tags,
            'selected_target_types': sorted(target_type_counts.keys()),
            'selected_verification_modes': sorted(verification_mode_counts.keys()),
            'selected_verification_scopes': sorted(verification_scope_counts.keys()),
            'selected_polarities': sorted(polarity_counts.keys()),
            'selected_target_summaries': [str(item.get('summary') or '').strip() for item in selected_targets[:3] if isinstance(item, dict)],
            'selection_bucket': classify_bucket(
                final_score=final_score,
                difficulty=difficulty,
                human_label=human_label,
                internal_count=len(internal_errors),
                external_count=len(external_errors),
                contradicted_count=contradicted_count,
                threshold=args.selection_threshold,
            ),
            'target_difficulty_scores': difficulty_meta['target_difficulty_scores'],
            'human_internal_errors': internal_errors,
            'human_external_errors': external_errors,
            'human_verification_uncertainties': uncertainties,
            'is_error': bool(record.get('is_error')),
            **prior_metadata,
        }
        enriched_rows.append(enriched)

    with enriched_jsonl.open('w', encoding='utf-8') as handle:
        for row in enriched_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    fieldnames = [
        'row_id', 'testcase_id', 'generation_id', 'variant_index', 'rollout_strategy', 'prompt_variant_type', 'caption',
        'model', 'img_path', 'final_score', 'summary_verdict', 'aggregate_label', 'textual_human_label', 'textual_strict_label',
        'difficulty_score_10', 'selected_target_count', 'ood_target_count', 'contradicted_target_count', 'uncertain_target_count',
        'partially_supported_target_count', 'supported_target_count', 'human_internal_error_count', 'human_external_error_count',
        'selection_bucket', 'issue_tags', 'recommendation_tags', 'micro_hints', 'selected_target_types', 'selected_verification_modes',
        'selected_target_summaries', 'prior_eval_label', 'prior_eval_score', 'prior_feedback_summary', 'prior_issue_tags',
        'prior_recommendation_tags', 'prior_feedback_signature', 'output_dir', 'final_report_path', 'is_error'
    ]
    with enriched_csv.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in enriched_rows:
            csv_row = dict(row)
            for key in ('issue_tags', 'recommendation_tags', 'micro_hints', 'selected_target_types', 'selected_verification_modes', 'selected_target_summaries', 'prior_issue_tags', 'prior_recommendation_tags'):
                csv_row[key] = ';'.join(str(item) for item in row.get(key, []))
            writer.writerow({key: csv_row.get(key) for key in fieldnames})

    def sort_rows(rows: list[dict[str, Any]], *, key: str) -> list[dict[str, Any]]:
        if key == 'hard_good':
            return sorted([r for r in rows if r['selection_bucket'] == 'hard_good'], key=lambda r: (-r['difficulty_score_10'], -r['final_score']))
        if key == 'hard_bad':
            return sorted([r for r in rows if r['selection_bucket'] == 'hard_bad'], key=lambda r: (-r['difficulty_score_10'], r['final_score']))
        if key == 'borderline':
            return sorted([r for r in rows if r['selection_bucket'] == 'borderline'], key=lambda r: (abs(r['final_score'] - args.selection_threshold), -r['difficulty_score_10']))
        if key == 'interesting_issue':
            return sorted([r for r in rows if r['selection_bucket'] == 'interesting_issue'], key=lambda r: (-(r['human_internal_error_count'] + r['human_external_error_count'] + r['contradicted_target_count']), -r['difficulty_score_10']))
        return []

    selection_views = {
        'hard_good_top20': sort_rows(enriched_rows, key='hard_good')[:20],
        'hard_bad_top20': sort_rows(enriched_rows, key='hard_bad')[:20],
        'borderline_top20': sort_rows(enriched_rows, key='borderline')[:20],
        'interesting_issue_top20': sort_rows(enriched_rows, key='interesting_issue')[:20],
        'bucket_counts': dict(Counter(row['selection_bucket'] for row in enriched_rows)),
    }
    selection_json.write_text(json.dumps(selection_views, ensure_ascii=False, indent=2), encoding='utf-8')

    bad_hard_cases = [
        row for row in enriched_rows
        if row['difficulty_score_10'] >= args.hard_difficulty_threshold
        and (
            row['final_score'] < bad_score_threshold
            or row['textual_human_label'] in {'SLIGHT_DEVIATION', 'CLEAR_DEVIATION', 'MISSING_OR_OPPOSITE'}
            or row['contradicted_target_count'] > 0
        )
    ]
    bad_hard_cases_sorted = sorted(bad_hard_cases, key=bad_case_sort_key)

    issue_target_counts = Counter()
    issue_type_counts = Counter()
    issue_severity_counts = Counter()
    recommendation_tag_counts = Counter()
    selected_target_type_counts = Counter()
    selected_verification_mode_counts = Counter()
    selected_verification_scope_counts = Counter()
    selected_polarity_counts = Counter()
    uncertainty_target_counts = Counter()

    for row in bad_hard_cases_sorted:
        for item in row['human_internal_errors'] + row['human_external_errors']:
            if not isinstance(item, dict):
                continue
            target = str(item.get('target', '')).strip().upper()
            severity = str(item.get('severity', '')).strip().upper()
            error_type = str(item.get('type', '')).strip().upper()
            if target:
                issue_target_counts[target] += 1
            if severity:
                issue_severity_counts[severity] += 1
            if error_type:
                issue_type_counts[error_type] += 1
        for item in row['human_verification_uncertainties']:
            if not isinstance(item, dict):
                continue
            target = str(item.get('target', '')).strip().upper()
            if target:
                uncertainty_target_counts[target] += 1
        recommendation_tag_counts.update(row['recommendation_tags'])
        selected_target_type_counts.update(row['selected_target_types'])
        selected_verification_mode_counts.update(row['selected_verification_modes'])
        selected_verification_scope_counts.update(row['selected_verification_scopes'])
        selected_polarity_counts.update(row['selected_polarities'])

    prompt_failure_summary = {
        'total_cases': len(enriched_rows),
        'bad_hard_case_count': len(bad_hard_cases_sorted),
        'hard_difficulty_threshold': args.hard_difficulty_threshold,
        'bad_score_threshold': bad_score_threshold,
        'issue_target_counts': counter_to_sorted_dict(issue_target_counts),
        'issue_type_counts': counter_to_sorted_dict(issue_type_counts),
        'issue_severity_counts': counter_to_sorted_dict(issue_severity_counts),
        'uncertainty_target_counts': counter_to_sorted_dict(uncertainty_target_counts),
        'recommendation_tag_counts': counter_to_sorted_dict(recommendation_tag_counts),
        'selected_target_type_counts': counter_to_sorted_dict(selected_target_type_counts),
        'selected_verification_mode_counts': counter_to_sorted_dict(selected_verification_mode_counts),
        'selected_verification_scope_counts': counter_to_sorted_dict(selected_verification_scope_counts),
        'selected_polarity_counts': counter_to_sorted_dict(selected_polarity_counts),
        'top_bad_hard_cases': [
            {
                'testcase_id': row['testcase_id'],
                'row_id': row['row_id'],
                'caption': row['caption'],
                'final_score': row['final_score'],
                'difficulty_score_10': row['difficulty_score_10'],
                'textual_human_label': row['textual_human_label'],
                'issue_tags': row['issue_tags'],
                'recommendation_tags': row['recommendation_tags'],
                'selected_target_summaries': row['selected_target_summaries'],
                'output_dir': row['output_dir'],
                'final_report_path': row['final_report_path'],
            }
            for row in bad_hard_cases_sorted[:50]
        ],
    }
    prompt_failure_summary_json.write_text(json.dumps(prompt_failure_summary, ensure_ascii=False, indent=2), encoding='utf-8')
    write_markdown_report(prompt_failure_report_md, prompt_failure_summary)
    print(json.dumps({
        'enriched_jsonl': str(enriched_jsonl),
        'enriched_csv': str(enriched_csv),
        'selection_json': str(selection_json),
        'prompt_failure_summary_json': str(prompt_failure_summary_json),
        'prompt_failure_report_md': str(prompt_failure_report_md),
        'row_count': len(enriched_rows),
        'bad_hard_case_count': len(bad_hard_cases_sorted),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
