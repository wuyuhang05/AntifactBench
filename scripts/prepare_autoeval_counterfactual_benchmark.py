from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Prepare AutoEval counterfactual benchmark inputs from AutoGen outputs.')
    parser.add_argument('--passed-jsonl', default='outputs/counter_real_synth_1000_image_desc_gpt54_run1/passed_samples.jsonl')
    parser.add_argument('--generated-images-jsonl', default='outputs/gpt_image_1p5_batch_run1/generated_images.jsonl')
    parser.add_argument('--failed-images-jsonl', default='outputs/gpt_image_1p5_batch_run1/failed_images.jsonl')
    parser.add_argument('--output-root', default='outputs/autoeval_gpt_image_1p5_eval')
    parser.add_argument('--benchmark-jsonl-name', default='T2I_eval_generated.jsonl')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--copy-images', action='store_true', help='Copy images instead of creating symlinks.')
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def ensure_scene_graph_payload(raw_graph: dict[str, Any], *, caption: str) -> dict[str, Any]:
    payload = dict(raw_graph)
    reasoning = dict(payload.get('reasoning_trace') or {})
    if not reasoning.get('input_caption'):
        reasoning['input_caption'] = caption
    payload['reasoning_trace'] = reasoning
    if not payload.get('caption'):
        payload['caption'] = caption
    payload.setdefault('nodes', [])
    payload.setdefault('edges', [])
    return payload


def materialize_image(src: Path, dst: Path, *, copy_images: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_images:
        shutil.copy2(src, dst)
        return
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def parse_sample_index(sample_id: str) -> int:
    suffix = sample_id.rsplit('-', 1)[-1]
    try:
        return int(suffix)
    except ValueError:
        return 10**9


def parse_variant_index(row: dict[str, Any]) -> int:
    value = row.get('variant_index')
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return 10**9


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    images_dir = output_root / 'images'
    scene_graphs_dir = output_root / 'scene_graphs'
    benchmark_jsonl_path = output_root / args.benchmark_jsonl_name
    metadata_path = output_root / 'prepare_metadata.json'
    skipped_path = output_root / 'skipped_generation_failures.jsonl'

    passed_rows = read_jsonl(Path(args.passed_jsonl).resolve())
    generated_rows = read_jsonl(Path(args.generated_images_jsonl).resolve())
    failed_rows = read_jsonl(Path(args.failed_images_jsonl).resolve())
    passed_by_sample = {str(row.get('sample_id') or ''): row for row in passed_rows}

    output_root.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    scene_graphs_dir.mkdir(parents=True, exist_ok=True)

    prepared_rows: list[dict[str, Any]] = []
    skipped_missing: list[dict[str, Any]] = []
    seen_generation_ids: set[str] = set()

    sorted_generated = sorted(
        generated_rows,
        key=lambda item: (
            parse_sample_index(str(item.get('sample_id') or '')),
            parse_variant_index(item),
            str(item.get('generation_id') or item.get('sample_id') or ''),
        ),
    )
    if args.limit is not None:
        sorted_generated = sorted_generated[: args.limit]

    for row_id, image_row in enumerate(sorted_generated):
        sample_id = str(image_row.get('sample_id') or '').strip()
        if not sample_id:
            continue
        generation_id = str(image_row.get('generation_id') or sample_id).strip()
        if not generation_id:
            skipped_missing.append({'sample_id': sample_id, 'reason': 'missing_generation_id'})
            continue
        if generation_id in seen_generation_ids:
            skipped_missing.append({'sample_id': sample_id, 'generation_id': generation_id, 'reason': 'duplicate_generation_id'})
            continue
        seen_generation_ids.add(generation_id)

        passed_row = passed_by_sample.get(sample_id)
        if passed_row is None:
            skipped_missing.append({'sample_id': sample_id, 'generation_id': generation_id, 'reason': 'missing_passed_prompt_row'})
            continue
        scene_graph = passed_row.get('canonicalized_graph')
        if not isinstance(scene_graph, dict):
            skipped_missing.append({'sample_id': sample_id, 'generation_id': generation_id, 'reason': 'missing_canonicalized_graph'})
            continue
        image_path = Path(str(image_row.get('image_path') or '')).resolve()
        if not image_path.exists():
            skipped_missing.append({'sample_id': sample_id, 'generation_id': generation_id, 'reason': 'missing_image_file', 'image_path': str(image_path)})
            continue

        ext = image_path.suffix or '.png'
        local_image_name = f'{generation_id}{ext}'
        local_image_path = images_dir / local_image_name
        materialize_image(image_path, local_image_path, copy_images=args.copy_images)

        caption = str(passed_row.get('generated_prompt') or image_row.get('base_prompt') or image_row.get('prompt') or '').strip()
        scene_graph_payload = ensure_scene_graph_payload(scene_graph, caption=caption)
        scene_graph_path = scene_graphs_dir / f'{sample_id}.json'
        scene_graph_path.write_text(json.dumps(scene_graph_payload, ensure_ascii=False, indent=2), encoding='utf-8')

        prior_metadata = {
            key: value
            for key, value in passed_row.items()
            if isinstance(key, str) and key.startswith('prior_')
        }
        prepared_rows.append(
            {
                'id': row_id,
                'testcase_id': sample_id,
                'caption': caption,
                'img_path': f'images/{local_image_name}',
                'score': None,
                'model': image_row.get('model') or 'unknown',
                'generation_id': generation_id,
                'variant_index': image_row.get('variant_index'),
                'rollout_strategy': image_row.get('rollout_strategy'),
                'prompt_variant_type': image_row.get('prompt_variant_type'),
                'generation_prompt': image_row.get('generation_prompt') or image_row.get('prompt'),
                'base_prompt': image_row.get('base_prompt') or caption,
                'micro_hints': image_row.get('micro_hints') or [],
                'attempt_id': image_row.get('attempt_id'),
                'source_image_path': str(image_path),
                **prior_metadata,
            }
        )

    with benchmark_jsonl_path.open('w', encoding='utf-8') as handle:
        for row in prepared_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    with skipped_path.open('w', encoding='utf-8') as handle:
        for row in failed_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        for row in skipped_missing:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')

    write_json(
        metadata_path,
        {
            'passed_jsonl': str(Path(args.passed_jsonl).resolve()),
            'generated_images_jsonl': str(Path(args.generated_images_jsonl).resolve()),
            'failed_images_jsonl': str(Path(args.failed_images_jsonl).resolve()),
            'benchmark_jsonl': str(benchmark_jsonl_path),
            'scene_graph_dir': str(scene_graphs_dir),
            'images_dir': str(images_dir),
            'prepared_count': len(prepared_rows),
            'unique_testcase_count': len({row['testcase_id'] for row in prepared_rows}),
            'failed_generation_count': len(failed_rows),
            'skipped_missing_count': len(skipped_missing),
            'copy_images': bool(args.copy_images),
        },
    )
    print(json.dumps({
        'prepared_count': len(prepared_rows),
        'unique_testcase_count': len({row['testcase_id'] for row in prepared_rows}),
        'output_root': str(output_root),
        'benchmark_jsonl': str(benchmark_jsonl_path),
        'scene_graph_dir': str(scene_graphs_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
