from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACT_ROOT = SCRIPT_DIR.parent
DEFAULT_AUTOEVAL_ROOT = SCRIPT_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run the feedback-guided bad-case rollout pipeline end to end.')
    parser.add_argument('--stage', choices=('select', 'generate', 'prepare', 'eval', 'enrich', 'aggregate', 'all'), default='all')
    parser.add_argument('--output-root', default='outputs/feedback_guided_badcase_pipeline_run1')
    parser.add_argument('--passed-jsonl', default='outputs/counter_real_synth_1000_image_desc_gpt54_run1/passed_samples.jsonl')
    parser.add_argument('--baseline-enriched-jsonl', default='outputs/autoeval_gpt_image_1p5_eval/runs_full_all_20260421/summary_enriched_cases.jsonl')
    parser.add_argument('--selection-label-field', default='aggregate_label')
    parser.add_argument('--selection-labels', default='CLEAR_DEVIATION,MISSING_OR_OPPOSITE')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--min-difficulty', type=float, default=None)
    parser.add_argument('--resume', action='store_true')

    parser.add_argument('--image-model', default='gpt-image-1.5')
    parser.add_argument('--exact-repeats', type=int, default=2)
    parser.add_argument('--micro-variant-count', type=int, default=6)
    parser.add_argument('--micro-prompt-source', choices=('heuristic', 'llm'), default='llm')
    parser.add_argument('--micro-llm-model', default='gpt5.2')
    parser.add_argument('--max-workers', type=int, default=0)
    parser.add_argument('--qpm', type=int, default=500)
    parser.add_argument('--tpm', type=int, default=5_000_000)
    parser.add_argument('--micro-llm-max-workers', type=int, default=0)
    parser.add_argument('--micro-llm-qpm', type=int, default=60)
    parser.add_argument('--micro-llm-tpm', type=int, default=0)
    parser.add_argument('--micro-llm-max-output-tokens', type=int, default=300)
    parser.add_argument('--size', default='1024x1024')
    parser.add_argument('--quality', default='medium')
    parser.add_argument('--output-format', choices=('png', 'jpeg', 'webp'), default='jpeg')
    parser.add_argument('--output-compression', type=int, default=90)
    parser.add_argument('--moderation', choices=('auto', 'low'), default='auto')
    parser.add_argument('--background', choices=('opaque', 'transparent', 'auto'), default='auto')
    parser.add_argument('--timeout-seconds', type=float, default=180.0)
    parser.add_argument('--max-retries', type=int, default=4)
    parser.add_argument('--copy-images', action='store_true')

    parser.add_argument('--autoeval-root', default=str(DEFAULT_AUTOEVAL_ROOT))
    parser.add_argument('--eval-max-workers', type=int, default=3)
    parser.add_argument('--main-model-version', default='gpt5.4')
    parser.add_argument('--planner-model-version', default='gpt5.4')
    parser.add_argument('--expert-fallback-model-version', default='gpt5.2')
    parser.add_argument('--adjudication-model-version', default='gpt5.4')
    parser.add_argument('--expert-config', default=None)
    return parser.parse_args()


def run_command(cmd: Sequence[str]) -> None:
    print(f'[run] {shlex.join(str(part) for part in cmd)}', flush=True)
    subprocess.run([str(part) for part in cmd], check=True)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root).resolve()
    selection_dir = output_root / 'selection'
    rollout_dir = output_root / 'rollout'
    benchmark_root = output_root / 'benchmark'
    eval_dir = output_root / 'eval'
    aggregate_dir = output_root / 'aggregate'
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    selected_jsonl = selection_dir / 'selected_bad_cases.jsonl'
    selected_metadata_json = selection_dir / 'selected_bad_cases.metadata.json'
    benchmark_jsonl = benchmark_root / 'T2I_eval_generated.jsonl'
    eval_summary_json = eval_dir / 'summary.json'
    aggregate_prefix = aggregate_dir / 'summary_multisample'

    script_paths = {
        'select': SCRIPT_DIR / 'build_feedback_guided_badcase_rollout_input.py',
        'generate': SCRIPT_DIR / 'run_gpt_image_rollout_batch.py',
        'prepare': SCRIPT_DIR / 'prepare_autoeval_counterfactual_benchmark.py',
        'enrich': SCRIPT_DIR / 'select_autoeval_counterfactual_cases.py',
        'aggregate': SCRIPT_DIR / 'aggregate_multisample_case_scores.py',
    }
    autoeval_root = Path(args.autoeval_root).resolve()
    eval_script = autoeval_root / 'run_claim_eval_benchmark.py'
    expert_config = (
        Path(args.expert_config).resolve()
        if args.expert_config
        else (ARTIFACT_ROOT / 'configs' / 'config_expert_required.yaml').resolve()
    )

    stages = ['select', 'generate', 'prepare', 'eval', 'enrich', 'aggregate'] if args.stage == 'all' else [args.stage]

    if 'select' in stages:
        ensure_parent(selected_jsonl)
        cmd = [
            sys.executable,
            str(script_paths['select']),
            '--passed-jsonl', args.passed_jsonl,
            '--baseline-enriched-jsonl', args.baseline_enriched_jsonl,
            '--output-jsonl', str(selected_jsonl),
            '--output-metadata-json', str(selected_metadata_json),
            '--selection-label-field', args.selection_label_field,
            '--selection-labels', args.selection_labels,
        ]
        if args.min_difficulty is not None:
            cmd.extend(['--min-difficulty', str(args.min_difficulty)])
        if args.limit is not None:
            cmd.extend(['--limit', str(args.limit)])
        run_command(cmd)

    if 'generate' in stages:
        if not selected_jsonl.exists():
            raise FileNotFoundError(f'missing selected input: {selected_jsonl}')
        cmd = [
            sys.executable,
            str(script_paths['generate']),
            '--input-jsonl', str(selected_jsonl),
            '--output-dir', str(rollout_dir),
            '--model', args.image_model,
            '--max-images', str(args.limit or 1000000),
            '--exact-repeats', str(args.exact_repeats),
            '--micro-variant-count', str(args.micro_variant_count),
            '--micro-prompt-source', args.micro_prompt_source,
            '--micro-llm-model', args.micro_llm_model,
            '--micro-llm-max-output-tokens', str(args.micro_llm_max_output_tokens),
            '--micro-llm-max-workers', str(args.micro_llm_max_workers),
            '--micro-llm-qpm', str(args.micro_llm_qpm),
            '--micro-llm-tpm', str(args.micro_llm_tpm),
            '--max-workers', str(args.max_workers),
            '--qpm', str(args.qpm),
            '--tpm', str(args.tpm),
            '--size', args.size,
            '--quality', args.quality,
            '--output-format', args.output_format,
            '--output-compression', str(args.output_compression),
            '--moderation', args.moderation,
            '--background', args.background,
            '--timeout-seconds', str(args.timeout_seconds),
            '--max-retries', str(args.max_retries),
        ]
        if args.resume:
            cmd.append('--resume')
        run_command(cmd)

    if 'prepare' in stages:
        if not selected_jsonl.exists():
            raise FileNotFoundError(f'missing selected input: {selected_jsonl}')
        cmd = [
            sys.executable,
            str(script_paths['prepare']),
            '--passed-jsonl', str(selected_jsonl),
            '--generated-images-jsonl', str(rollout_dir / 'generated_images.jsonl'),
            '--failed-images-jsonl', str(rollout_dir / 'failed_images.jsonl'),
            '--output-root', str(benchmark_root),
        ]
        if args.copy_images:
            cmd.append('--copy-images')
        run_command(cmd)

    if 'eval' in stages:
        if not benchmark_jsonl.exists():
            raise FileNotFoundError(f'missing benchmark jsonl: {benchmark_jsonl}')
        cmd = [
            sys.executable,
            str(eval_script),
            '--jsonl', str(benchmark_jsonl),
            '--scene-graph-dir', str(benchmark_root / 'scene_graphs'),
            '--output-dir', str(eval_dir),
            '--stage', 'all',
            '--textual-adjudication',
            '--main-model-version', args.main_model_version,
            '--planner-model-version', args.planner_model_version,
            '--expert-fallback-model-version', args.expert_fallback_model_version,
            '--adjudication-model-version', args.adjudication_model_version,
            '--max-workers', str(args.eval_max_workers),
            '--expert-config', str(expert_config),
        ]
        if args.resume:
            cmd.append('--resume')
        run_command(cmd)

    if 'enrich' in stages:
        if not eval_summary_json.exists():
            raise FileNotFoundError(f'missing eval summary: {eval_summary_json}')
        cmd = [
            sys.executable,
            str(script_paths['enrich']),
            '--summary-json', str(eval_summary_json),
            '--benchmark-jsonl', str(benchmark_jsonl),
        ]
        run_command(cmd)

    if 'aggregate' in stages:
        if not eval_summary_json.exists():
            raise FileNotFoundError(f'missing eval summary: {eval_summary_json}')
        cmd = [
            sys.executable,
            str(script_paths['aggregate']),
            '--summary-json', str(eval_summary_json),
            '--benchmark-jsonl', str(benchmark_jsonl),
            '--output-prefix', str(aggregate_prefix),
        ]
        run_command(cmd)

    summary = {
        'output_root': str(output_root),
        'selected_jsonl': str(selected_jsonl),
        'selected_metadata_json': str(selected_metadata_json),
        'rollout_dir': str(rollout_dir),
        'benchmark_root': str(benchmark_root),
        'eval_dir': str(eval_dir),
        'eval_summary_json': str(eval_summary_json),
        'aggregate_prefix': str(aggregate_prefix),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
