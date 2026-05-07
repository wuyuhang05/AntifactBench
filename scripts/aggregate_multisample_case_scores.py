from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


PASS_THRESHOLDS = (0.55, 0.70, 0.85)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Aggregate AutoEval scores for rollout multisample cases.')
    parser.add_argument('--summary-json', required=True)
    parser.add_argument('--benchmark-jsonl', required=True)
    parser.add_argument('--enriched-jsonl', default=None)
    parser.add_argument('--output-prefix', default=None)
    parser.add_argument('--difficulty-threshold', type=float, default=8.0)
    parser.add_argument('--hard-salvageable-max-threshold', type=float, default=0.85)
    parser.add_argument('--hard-salvageable-mean-threshold', type=float, default=0.55)
    parser.add_argument('--hard-salvageable-gap-threshold', type=float, default=0.25)
    parser.add_argument('--hard-salvageable-pass70-threshold', type=float, default=0.34)
    parser.add_argument('--micro-helpful-max-improvement', type=float, default=0.10)
    parser.add_argument('--micro-helpful-mean-improvement', type=float, default=0.08)
    parser.add_argument('--hopeless-max-threshold', type=float, default=0.55)
    parser.add_argument('--hopeless-mean-threshold', type=float, default=0.35)
    parser.add_argument('--min-unique-images', type=int, default=4)
    parser.add_argument('--near-duplicate-dhash-threshold', type=int, default=6)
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


def safe_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def benchmark_map(path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    rows = read_jsonl(path)
    return {(str(row.get('testcase_id') or ''), safe_int(row.get('id'))): row for row in rows}


def enriched_map(path: Path | None) -> dict[tuple[str, int], dict[str, Any]]:
    if path is None or not path.exists():
        return {}
    rows = read_jsonl(path)
    return {(str(row.get('testcase_id') or ''), safe_int(row.get('row_id'))): row for row in rows}


def resolve_image_path(record: dict[str, Any], benchmark_row: dict[str, Any], benchmark_jsonl_path: Path) -> Path | None:
    record_img = str(record.get('img_path') or '').strip()
    if record_img:
        candidate = Path(record_img)
        if candidate.exists():
            return candidate.resolve()
    source_image = str(benchmark_row.get('source_image_path') or '').strip()
    if source_image:
        candidate = Path(source_image)
        if candidate.exists():
            return candidate.resolve()
    benchmark_img = str(benchmark_row.get('img_path') or '').strip()
    if benchmark_img:
        candidate = (benchmark_jsonl_path.parent / benchmark_img).resolve()
        if candidate.exists():
            return candidate
    return None


def sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def dhash_hex(path: Path | None, *, hash_size: int = 8) -> str | None:
    if path is None or not path.exists():
        return None
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert('L').resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = list(image.getdata())
    rows = [pixels[index * (hash_size + 1):(index + 1) * (hash_size + 1)] for index in range(hash_size)]
    bits = ''.join('1' if row[index] > row[index + 1] else '0' for row in rows for index in range(hash_size))
    width = math.ceil(len(bits) / 4)
    return format(int(bits, 2), f'0{width}x')


def dhash_hamming(left: str | None, right: str | None) -> int | None:
    if not left or not right:
        return None
    return (int(left, 16) ^ int(right, 16)).bit_count()


def pass_rate(scores: list[float], threshold: float) -> float:
    if not scores:
        return 0.0
    return sum(1 for score in scores if score >= threshold) / len(scores)


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def max_or_none(values: list[float]) -> float | None:
    return max(values) if values else None


def min_or_none(values: list[float]) -> float | None:
    return min(values) if values else None


def stdev_or_zero(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return statistics.pstdev(values)


def median_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return statistics.median(values)


def rounded(value: float | None, digits: int = 4) -> float | None:
    if value is None:
        return None
    return round(value, digits)


def first_non_empty_scalar(variants: list[dict[str, Any]], key: str) -> Any:
    for row in variants:
        value = row.get(key)
        if value not in (None, '', []):
            return value
    return None


def first_non_empty_list(variants: list[dict[str, Any]], key: str) -> list[Any]:
    for row in variants:
        value = row.get(key)
        if isinstance(value, list) and value:
            return value
    return []


def summarize_grouped_uplift(rows: list[dict[str, Any]], *, field_name: str, top_k: int | None = None) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        raw_value = row.get(field_name)
        if isinstance(raw_value, list):
            values = [str(item).strip() for item in raw_value if str(item).strip()]
        else:
            values = [str(raw_value).strip()] if str(raw_value or '').strip() else []
        for value in values:
            grouped[value].append(row)
    summaries: list[dict[str, Any]] = []
    for key, items in grouped.items():
        prior_scores = [float(value) for value in (row.get('prior_baseline_score') for row in items) if value is not None]
        best_overall = [float(value) for value in (row.get('best_overall_uplift_vs_prior') for row in items) if value is not None]
        best_micro = [float(value) for value in (row.get('best_micro_uplift_vs_prior') for row in items) if value is not None]
        mean_micro = [float(value) for value in (row.get('mean_micro_uplift_vs_prior') for row in items) if value is not None]
        summaries.append(
            {
                'key': key,
                'case_count': len(items),
                'mean_prior_score': rounded(mean_or_none(prior_scores)),
                'mean_best_overall_uplift_vs_prior': rounded(mean_or_none(best_overall)),
                'mean_best_micro_uplift_vs_prior': rounded(mean_or_none(best_micro)),
                'mean_mean_micro_uplift_vs_prior': rounded(mean_or_none(mean_micro)),
                'hard_salvageable_count': sum(1 for row in items if row.get('hard_salvageable')),
                'micro_helpful_count': sum(1 for row in items if row.get('micro_helpful')),
            }
        )
    summaries.sort(key=lambda row: (-row['case_count'], -(row.get('mean_best_micro_uplift_vs_prior') or -1e9), row['key']))
    if top_k is not None:
        summaries = summaries[:top_k]
    return summaries


def summarize_variant(variant: dict[str, Any]) -> dict[str, Any]:
    return {
        'row_id': variant['row_id'],
        'generation_id': variant['generation_id'],
        'variant_index': variant['variant_index'],
        'rollout_strategy': variant['rollout_strategy'],
        'prompt_variant_type': variant['prompt_variant_type'],
        'final_score': rounded(variant['final_score']),
        'aggregate_label': variant['aggregate_label'],
        'textual_human_label': variant['textual_human_label'],
        'img_path': variant['resolved_img_path'],
        'micro_hints': variant['micro_hints'],
        'issue_tags': variant['issue_tags'],
        'recommendation_tags': variant['recommendation_tags'],
    }


def build_group_summary(
    testcase_id: str,
    variants: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    variants = sorted(variants, key=lambda row: (safe_int(row.get('variant_index'), 10**9), row.get('generation_id') or '', row['row_id']))
    scores = [float(row['final_score']) for row in variants]
    exact_scores = [float(row['final_score']) for row in variants if row.get('rollout_strategy') == 'exact_repeat']
    micro_scores = [float(row['final_score']) for row in variants if row.get('rollout_strategy') == 'micro_prompt']
    baseline_mean = mean_or_none(exact_scores) if exact_scores else mean_or_none(scores)
    overall_mean = mean_or_none(scores) or 0.0
    overall_max = max_or_none(scores) or 0.0
    overall_min = min_or_none(scores) or 0.0
    overall_std = stdev_or_zero(scores)
    overall_median = median_or_none(scores) or 0.0
    gap = overall_max - overall_mean
    difficulty = max((safe_float(row.get('difficulty_score_10')) or 0.0 for row in variants), default=0.0)

    pass_rates = {threshold: pass_rate(scores, threshold) for threshold in PASS_THRESHOLDS}
    exact_mean = mean_or_none(exact_scores)
    exact_max = max_or_none(exact_scores)
    micro_mean = mean_or_none(micro_scores)
    micro_max = max_or_none(micro_scores)
    prior_baseline_score = safe_float(first_non_empty_scalar(variants, 'prior_eval_score'))
    prior_eval_label = first_non_empty_scalar(variants, 'prior_eval_label')
    prior_feedback_summary = first_non_empty_scalar(variants, 'prior_feedback_summary')
    prior_feedback_signature = first_non_empty_scalar(variants, 'prior_feedback_signature')
    prior_issue_tags = first_non_empty_list(variants, 'prior_issue_tags')
    prior_recommendation_tags = first_non_empty_list(variants, 'prior_recommendation_tags')

    sha_values = [row['sha256'] for row in variants if row.get('sha256')]
    dhash_values = [row['dhash'] for row in variants if row.get('dhash')]
    dhash_distances = [
        distance for distance in (
            dhash_hamming(left.get('dhash'), right.get('dhash')) for left, right in combinations(variants, 2)
        ) if distance is not None
    ]
    near_duplicate_pair_count = sum(1 for distance in dhash_distances if distance <= args.near_duplicate_dhash_threshold)
    unique_sha_count = len(set(sha_values))
    unique_dhash_count = len(set(dhash_values))

    low_score_variants = [row for row in variants if float(row['final_score']) < 0.70]
    if not low_score_variants:
        low_score_variants = variants
    issue_counts: Counter[str] = Counter()
    recommendation_counts: Counter[str] = Counter()
    human_label_counts: Counter[str] = Counter()
    aggregate_label_counts: Counter[str] = Counter()
    for row in low_score_variants:
        issue_counts.update(str(item) for item in row.get('issue_tags', []))
        recommendation_counts.update(str(item) for item in row.get('recommendation_tags', []))
    for row in variants:
        if row.get('textual_human_label'):
            human_label_counts[str(row['textual_human_label'])] += 1
        if row.get('aggregate_label'):
            aggregate_label_counts[str(row['aggregate_label'])] += 1

    best_variant = max(variants, key=lambda row: (float(row['final_score']), -safe_int(row.get('variant_index'), 10**9)))
    worst_variant = min(variants, key=lambda row: (float(row['final_score']), safe_int(row.get('variant_index'), 10**9)))

    hard_salvageable = (
        difficulty >= args.difficulty_threshold
        and overall_max >= args.hard_salvageable_max_threshold
        and (baseline_mean if baseline_mean is not None else overall_mean) <= args.hard_salvageable_mean_threshold
        and gap >= args.hard_salvageable_gap_threshold
        and pass_rates[0.70] <= args.hard_salvageable_pass70_threshold
        and unique_dhash_count >= min(args.min_unique_images, len(variants))
    )
    micro_helpful = (
        micro_max is not None
        and exact_max is not None
        and (
            micro_max >= exact_max + args.micro_helpful_max_improvement
            or ((micro_mean or 0.0) >= (exact_mean or 0.0) + args.micro_helpful_mean_improvement)
        )
    )
    hopeless_hard = (
        difficulty >= args.difficulty_threshold
        and overall_max < args.hopeless_max_threshold
        and overall_mean < args.hopeless_mean_threshold
    )
    low_diversity = unique_dhash_count < min(args.min_unique_images, len(variants))

    selection_reasons: list[str] = []
    if hard_salvageable:
        selection_reasons.append('high_difficulty_low_mean_high_max')
    if micro_helpful:
        selection_reasons.append('micro_prompt_improves_over_exact')
    if hopeless_hard:
        selection_reasons.append('consistently_low_across_rollout')
    if low_diversity:
        selection_reasons.append('low_visual_diversity')

    best_exact_uplift_vs_prior = (exact_max - prior_baseline_score) if exact_max is not None and prior_baseline_score is not None else None
    best_micro_uplift_vs_prior = (micro_max - prior_baseline_score) if micro_max is not None and prior_baseline_score is not None else None
    best_overall_uplift_vs_prior = (overall_max - prior_baseline_score) if prior_baseline_score is not None else None
    mean_micro_uplift_vs_prior = (micro_mean - prior_baseline_score) if micro_mean is not None and prior_baseline_score is not None else None

    return {
        'testcase_id': testcase_id,
        'caption': variants[0].get('caption', ''),
        'base_prompt': variants[0].get('base_prompt', ''),
        'prior_eval_label': prior_eval_label,
        'prior_baseline_score': rounded(prior_baseline_score),
        'prior_feedback_summary': prior_feedback_summary,
        'prior_feedback_signature': prior_feedback_signature,
        'prior_issue_tags': prior_issue_tags,
        'prior_recommendation_tags': prior_recommendation_tags,
        'difficulty_score_10': rounded(difficulty, 2),
        'variant_count': len(variants),
        'exact_variant_count': len(exact_scores),
        'micro_variant_count': len(micro_scores),
        'overall_mean': rounded(overall_mean),
        'overall_median': rounded(overall_median),
        'overall_std': rounded(overall_std),
        'overall_min': rounded(overall_min),
        'overall_max': rounded(overall_max),
        'score_gap': rounded(gap),
        'exact_mean': rounded(exact_mean),
        'exact_max': rounded(exact_max),
        'micro_mean': rounded(micro_mean),
        'micro_max': rounded(micro_max),
        'best_exact_uplift_vs_prior': rounded(best_exact_uplift_vs_prior),
        'best_micro_uplift_vs_prior': rounded(best_micro_uplift_vs_prior),
        'best_overall_uplift_vs_prior': rounded(best_overall_uplift_vs_prior),
        'mean_micro_uplift_vs_prior': rounded(mean_micro_uplift_vs_prior),
        'pass_rate_at_0_55': rounded(pass_rates[0.55]),
        'pass_rate_at_0_70': rounded(pass_rates[0.70]),
        'pass_rate_at_0_85': rounded(pass_rates[0.85]),
        'unique_sha256_count': unique_sha_count,
        'unique_dhash_count': unique_dhash_count,
        'near_duplicate_pair_count': near_duplicate_pair_count,
        'min_dhash_distance': min(dhash_distances) if dhash_distances else None,
        'max_dhash_distance': max(dhash_distances) if dhash_distances else None,
        'human_label_counts': dict(human_label_counts),
        'aggregate_label_counts': dict(aggregate_label_counts),
        'dominant_issue_tags': [key for key, _ in issue_counts.most_common(6)],
        'dominant_recommendation_tags': [key for key, _ in recommendation_counts.most_common(6)],
        'hard_salvageable': hard_salvageable,
        'micro_helpful': micro_helpful,
        'hopeless_hard': hopeless_hard,
        'low_diversity': low_diversity,
        'selection_reasons': selection_reasons,
        'best_variant': summarize_variant(best_variant),
        'worst_variant': summarize_variant(worst_variant),
        'variants': [summarize_variant(row) for row in variants],
    }


def write_markdown_report(path: Path, views: dict[str, Any]) -> None:
    lines: list[str] = []
    lines.append('# Multisample Rollout Report')
    lines.append('')
    lines.append('## Summary')
    lines.append('')
    lines.append(f"- testcase_count: {views['testcase_count']}")
    lines.append(f"- hard_salvageable_count: {views['bucket_counts'].get('hard_salvageable', 0)}")
    lines.append(f"- micro_helpful_count: {views['bucket_counts'].get('micro_helpful', 0)}")
    lines.append(f"- hopeless_hard_count: {views['bucket_counts'].get('hopeless_hard', 0)}")
    lines.append(f"- low_diversity_count: {views['bucket_counts'].get('low_diversity', 0)}")
    lines.append('')
    lines.append('## Uplift By Prior Label')
    lines.append('')
    prior_label_rows = views.get('uplift_by_prior_eval_label') or []
    if prior_label_rows:
        for row in prior_label_rows:
            lines.append(
                f"- {row['key']}: count={row['case_count']}, mean_best_micro_uplift={row['mean_best_micro_uplift_vs_prior']}, mean_best_overall_uplift={row['mean_best_overall_uplift_vs_prior']}"
            )
    else:
        lines.append('- none')
    lines.append('')
    sections = (
        ('Hard Salvageable', views['hard_salvageable_top50']),
        ('Micro Helpful', views['micro_helpful_top50']),
        ('Hopeless Hard', views['hopeless_hard_top50']),
        ('Low Diversity', views['low_diversity_top50']),
    )
    for title, rows in sections:
        lines.append(f'## {title}')
        lines.append('')
        if not rows:
            lines.append('- none')
            lines.append('')
            continue
        for row in rows[:15]:
            lines.append(
                f"- {row['testcase_id']}: diff={row['difficulty_score_10']}, mean={row['overall_mean']}, max={row['overall_max']}, gap={row['score_gap']}, reasons={', '.join(row['selection_reasons']) or 'none'}"
            )
            lines.append(f"  - caption: {row['caption']}")
            lines.append(
                f"  - best={row['best_variant']['generation_id']} ({row['best_variant']['final_score']}) | worst={row['worst_variant']['generation_id']} ({row['worst_variant']['final_score']})"
            )
            lines.append(f"  - issue_tags: {', '.join(row['dominant_issue_tags']) or 'none'}")
            lines.append(f"  - recommendation_tags: {', '.join(row['dominant_recommendation_tags']) or 'none'}")
        lines.append('')
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main() -> None:
    args = parse_args()
    summary_path = Path(args.summary_json).resolve()
    benchmark_path = Path(args.benchmark_jsonl).resolve()
    inferred_enriched = summary_path.with_name(summary_path.stem + '_enriched_cases.jsonl')
    enriched_path = Path(args.enriched_jsonl).resolve() if args.enriched_jsonl else (inferred_enriched if inferred_enriched.exists() else None)
    prefix = Path(args.output_prefix).resolve() if args.output_prefix else summary_path.with_name(summary_path.stem + '_multisample')

    groups_jsonl_path = prefix.with_name(prefix.name + '_groups.jsonl')
    groups_csv_path = prefix.with_name(prefix.name + '_groups.csv')
    selection_json_path = prefix.with_name(prefix.name + '_selection_views.json')
    report_md_path = prefix.with_name(prefix.name + '_report.md')
    groups_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    summary_payload = read_json(summary_path)
    benchmark_rows = benchmark_map(benchmark_path)
    enriched_rows = enriched_map(enriched_path)

    testcase_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing_benchmark = 0
    for record in summary_payload.get('records', []):
        testcase_id = str(record.get('testcase_id') or '')
        row_id = safe_int(record.get('row_id'))
        key = (testcase_id, row_id)
        benchmark_row = benchmark_rows.get(key, {})
        if not benchmark_row:
            missing_benchmark += 1
        enriched_row = enriched_rows.get(key, {})
        image_path = resolve_image_path(record, benchmark_row, benchmark_path)
        testcase_groups[testcase_id].append(
            {
                'row_id': row_id,
                'testcase_id': testcase_id,
                'generation_id': str(benchmark_row.get('generation_id') or f'{testcase_id}__row_{row_id:04d}'),
                'variant_index': benchmark_row.get('variant_index'),
                'rollout_strategy': benchmark_row.get('rollout_strategy') or 'single',
                'prompt_variant_type': benchmark_row.get('prompt_variant_type') or 'base',
                'caption': benchmark_row.get('caption', ''),
                'base_prompt': benchmark_row.get('base_prompt', benchmark_row.get('caption', '')),
                'generation_prompt': benchmark_row.get('generation_prompt', benchmark_row.get('caption', '')),
                'micro_hints': list(benchmark_row.get('micro_hints') or []),
                'final_score': safe_float(record.get('final_score')) or 0.0,
                'aggregate_label': record.get('aggregate_label'),
                'textual_human_label': record.get('textual_adjudication_human_label'),
                'difficulty_score_10': enriched_row.get('difficulty_score_10'),
                'issue_tags': as_list(enriched_row.get('issue_tags')),
                'recommendation_tags': as_list(enriched_row.get('recommendation_tags')),
                'prior_eval_label': benchmark_row.get('prior_eval_label'),
                'prior_eval_score': safe_float(benchmark_row.get('prior_eval_score')),
                'prior_feedback_summary': benchmark_row.get('prior_feedback_summary'),
                'prior_feedback_signature': benchmark_row.get('prior_feedback_signature'),
                'prior_issue_tags': as_list(benchmark_row.get('prior_issue_tags')),
                'prior_recommendation_tags': as_list(benchmark_row.get('prior_recommendation_tags')),
                'resolved_img_path': str(image_path) if image_path else '',
                'sha256': sha256_file(image_path),
                'dhash': dhash_hex(image_path),
            }
        )

    group_rows = [build_group_summary(testcase_id, variants, args=args) for testcase_id, variants in sorted(testcase_groups.items())]

    def sort_key_hard(row: dict[str, Any]) -> tuple[float, float, float]:
        return (-float(row['score_gap'] or 0.0), -float(row['difficulty_score_10'] or 0.0), float(row['overall_mean'] or 0.0))

    def sort_key_micro(row: dict[str, Any]) -> tuple[float, float, float]:
        exact_max = row.get('exact_max') or 0.0
        micro_max = row.get('micro_max') or 0.0
        exact_mean = row.get('exact_mean') or 0.0
        micro_mean = row.get('micro_mean') or 0.0
        return (-(micro_max - exact_max), -(micro_mean - exact_mean), -float(row['difficulty_score_10'] or 0.0))

    hard_salvageable_rows = sorted([row for row in group_rows if row['hard_salvageable']], key=sort_key_hard)
    micro_helpful_rows = sorted([row for row in group_rows if row['micro_helpful']], key=sort_key_micro)
    hopeless_rows = sorted([row for row in group_rows if row['hopeless_hard']], key=lambda row: (float(row['overall_max']), float(row['overall_mean']), -float(row['difficulty_score_10'] or 0.0)))
    low_diversity_rows = sorted([row for row in group_rows if row['low_diversity']], key=lambda row: (row['unique_dhash_count'], row['near_duplicate_pair_count'], -row['variant_count']))

    with groups_jsonl_path.open('w', encoding='utf-8') as handle:
        for row in group_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    fieldnames = [
        'testcase_id', 'prior_eval_label', 'prior_baseline_score', 'difficulty_score_10', 'variant_count', 'exact_variant_count', 'micro_variant_count',
        'overall_mean', 'overall_median', 'overall_std', 'overall_min', 'overall_max', 'score_gap',
        'exact_mean', 'exact_max', 'micro_mean', 'micro_max',
        'best_exact_uplift_vs_prior', 'best_micro_uplift_vs_prior', 'best_overall_uplift_vs_prior', 'mean_micro_uplift_vs_prior',
        'pass_rate_at_0_55', 'pass_rate_at_0_70', 'pass_rate_at_0_85',
        'unique_sha256_count', 'unique_dhash_count', 'near_duplicate_pair_count',
        'hard_salvageable', 'micro_helpful', 'hopeless_hard', 'low_diversity',
        'selection_reasons', 'dominant_issue_tags', 'dominant_recommendation_tags', 'prior_issue_tags', 'prior_recommendation_tags',
        'best_variant', 'worst_variant', 'caption'
    ]
    with groups_csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in group_rows:
            csv_row = dict(row)
            csv_row['selection_reasons'] = ';'.join(row['selection_reasons'])
            csv_row['dominant_issue_tags'] = ';'.join(row['dominant_issue_tags'])
            csv_row['dominant_recommendation_tags'] = ';'.join(row['dominant_recommendation_tags'])
            csv_row['prior_issue_tags'] = ';'.join(str(item) for item in row.get('prior_issue_tags', []))
            csv_row['prior_recommendation_tags'] = ';'.join(str(item) for item in row.get('prior_recommendation_tags', []))
            csv_row['best_variant'] = row['best_variant']['generation_id']
            csv_row['worst_variant'] = row['worst_variant']['generation_id']
            writer.writerow({key: csv_row.get(key) for key in fieldnames})

    selection_views = {
        'summary_json': str(summary_path),
        'benchmark_jsonl': str(benchmark_path),
        'enriched_jsonl': str(enriched_path) if enriched_path else None,
        'testcase_count': len(group_rows),
        'missing_benchmark_rows': missing_benchmark,
        'bucket_counts': {
            'hard_salvageable': len(hard_salvageable_rows),
            'micro_helpful': len(micro_helpful_rows),
            'hopeless_hard': len(hopeless_rows),
            'low_diversity': len(low_diversity_rows),
        },
        'uplift_by_prior_eval_label': summarize_grouped_uplift(group_rows, field_name='prior_eval_label'),
        'uplift_by_prior_issue_tag_top20': summarize_grouped_uplift(group_rows, field_name='prior_issue_tags', top_k=20),
        'uplift_by_prior_recommendation_tag_top20': summarize_grouped_uplift(group_rows, field_name='prior_recommendation_tags', top_k=20),
        'hard_salvageable_top50': hard_salvageable_rows[:50],
        'micro_helpful_top50': micro_helpful_rows[:50],
        'hopeless_hard_top50': hopeless_rows[:50],
        'low_diversity_top50': low_diversity_rows[:50],
    }
    selection_json_path.write_text(json.dumps(selection_views, ensure_ascii=False, indent=2), encoding='utf-8')
    write_markdown_report(report_md_path, selection_views)

    print(json.dumps({
        'groups_jsonl': str(groups_jsonl_path),
        'groups_csv': str(groups_csv_path),
        'selection_json': str(selection_json_path),
        'report_md': str(report_md_path),
        'testcase_count': len(group_rows),
        'hard_salvageable_count': len(hard_salvageable_rows),
        'micro_helpful_count': len(micro_helpful_rows),
        'hopeless_hard_count': len(hopeless_rows),
        'low_diversity_count': len(low_diversity_rows),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
