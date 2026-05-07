from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

from autoeval.common.config_loader import load_visual_expert_runtime_config
from autoeval.main.run_benchmark import BenchmarkRunConfig, run_benchmark
from autoeval.llm.gpt_client import validate_model_version_key
from prompts.aggregate.textual_human_prompt_variants import (
    DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT,
    TEXTUAL_HUMAN_PROMPT_VARIANTS,
    normalize_textual_human_prompt_variant,
)
from prompts.stage1.target_proposal import (
    DEFAULT_STAGE1_TARGET_PROPOSAL_PROMPT_VARIANT,
    STAGE1_TARGET_PROPOSAL_PROMPT_VARIANTS,
    normalize_stage1_target_proposal_prompt_variant,
)
from prompts.stage2.planner import (
    DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT,
    STAGE2_PLANNER_PROMPT_VARIANTS,
    normalize_stage2_planner_prompt_variant,
)


ARTIFACT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL = str(ARTIFACT_ROOT / "examples" / "smoke_eval" / "benchmark.jsonl")
DEFAULT_SCENE_GRAPH_DIR = str(ARTIFACT_ROOT / "examples" / "smoke_eval" / "scene_graphs")
DEFAULT_OUTPUT_DIR = "outputs/holistic_counterfactual_benchmark"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the holistic-first counterfactual benchmark evaluator.")
    parser.add_argument("--jsonl", default=DEFAULT_JSONL)
    parser.add_argument(
        "--annotations-jsonl",
        default=None,
        help="Optional annotations jsonl to use as benchmark ground truth during aggregate summarization.",
    )
    parser.add_argument("--scene-graph-dir", default=DEFAULT_SCENE_GRAPH_DIR)
    parser.add_argument(
        "--limit-cases",
        type=int,
        default=None,
        help="Limit the number of aligned scene-graph testcase ids. Defaults to unlimited.",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--debug",
        type=int,
        default=None,
        help="Debug mode: only run the first N aligned benchmark rows. Overrides --max-rows when set.",
    )
    parser.add_argument("--score-threshold", type=float, default=0.55)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "scene_graph", "stage1", "stage2", "aggregate"],
        help="Run the full pipeline or a single benchmark stage. Defaults to all.",
    )
    parser.add_argument("--max-targets", type=int, default=6)
    parser.add_argument(
        "--main-model-version",
        default="gpt5.4",
        help="MODEL_VERSIONS key for Stage 1 and other main non-planner LLM calls. Defaults to gpt5.4.",
    )
    parser.add_argument(
        "--planner-model-version",
        default="gpt5.4",
        help="MODEL_VERSIONS key for the Stage 2 planner model. Defaults to gpt5.4.",
    )
    parser.add_argument(
        "--expert-fallback-model-version",
        default="gpt5.2",
        help="MODEL_VERSIONS key for GPT fallback visual experts. Defaults to gpt5.2.",
    )
    parser.add_argument(
        "--adjudication-model-version",
        default=None,
        help="MODEL_VERSIONS key for aggregate-time textual adjudication. Defaults to --main-model-version.",
    )
    parser.add_argument(
        "--textual-adjudication",
        action="store_true",
        help="Run an extra text-only GPT adjudication during aggregate and save the four-way label in final_report.",
    )
    parser.add_argument(
        "--textual-human-prompt-variant",
        default=DEFAULT_TEXTUAL_HUMAN_PROMPT_VARIANT,
        choices=TEXTUAL_HUMAN_PROMPT_VARIANTS,
        help="Prompt variant for human-label textual adjudication during aggregate.",
    )
    parser.add_argument(
        "--stage1-target-prompt-variant",
        default=DEFAULT_STAGE1_TARGET_PROPOSAL_PROMPT_VARIANT,
        choices=STAGE1_TARGET_PROPOSAL_PROMPT_VARIANTS,
        help="Prompt variant for Stage 1 target proposal.",
    )
    parser.add_argument(
        "--stage2-planner-prompt-variant",
        default=DEFAULT_STAGE2_PLANNER_PROMPT_VARIANT,
        choices=STAGE2_PLANNER_PROMPT_VARIANTS,
        help="Prompt variant for Stage 2 planner.",
    )
    parser.add_argument("--verbose", action="store_true", help="Print realtime Stage 1 / Stage 2 progress logs to stderr.")
    parser.add_argument("--no-progress", action="store_true", help="Disable the benchmark progress bar.")
    parser.add_argument("--resume", action="store_true", help="Reuse non-error row results already present in --output-dir and rerun only missing/error rows.")
    parser.add_argument("--max-workers", type=int, default=1, help="Number of benchmark cases to schedule concurrently.")
    parser.add_argument(
        "--expert-config",
        default=None,
        help="Path to config_expert.yaml. Defaults to the repository root config_expert.yaml.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.debug is not None and args.debug < 1:
        raise ValueError("--debug must be a positive integer.")
    main_model_version = validate_model_version_key(args.main_model_version)
    planner_model_version = validate_model_version_key(args.planner_model_version)
    expert_fallback_model_version = validate_model_version_key(args.expert_fallback_model_version)
    adjudication_model_version = (
        validate_model_version_key(args.adjudication_model_version)
        if args.adjudication_model_version is not None
        else None
    )
    textual_human_prompt_variant = normalize_textual_human_prompt_variant(args.textual_human_prompt_variant)
    stage1_target_prompt_variant = normalize_stage1_target_proposal_prompt_variant(args.stage1_target_prompt_variant)
    stage2_planner_prompt_variant = normalize_stage2_planner_prompt_variant(args.stage2_planner_prompt_variant)
    visual_expert_runtime, controller_budgets, benchmark_runtime, expert_config_path = load_visual_expert_runtime_config(args.expert_config)
    max_rows = args.debug if args.debug is not None else args.max_rows
    payload = run_benchmark(
        BenchmarkRunConfig(
            jsonl_path=args.jsonl,
            annotations_jsonl=args.annotations_jsonl,
            scene_graph_dir=args.scene_graph_dir,
            output_dir=args.output_dir,
            expert_config_path=expert_config_path,
            limit_cases=args.limit_cases,
            max_rows=max_rows,
            score_threshold=args.score_threshold,
            max_targets=args.max_targets,
            main_model_version=main_model_version,
            planner_model_version=planner_model_version,
            expert_fallback_model_version=expert_fallback_model_version,
            adjudication_model_version=adjudication_model_version,
            enable_textual_adjudication=args.textual_adjudication,
            textual_human_prompt_variant=textual_human_prompt_variant,
            stage1_target_prompt_variant=stage1_target_prompt_variant,
            stage2_planner_prompt_variant=stage2_planner_prompt_variant,
            verbose=args.verbose,
            show_progress=not args.no_progress,
            resume=args.resume,
            max_workers=args.max_workers,
            controller_budgets=controller_budgets,
            visual_expert_runtime=visual_expert_runtime,
            benchmark_runtime=benchmark_runtime,
            stage=args.stage,
        )
    )
    summary_name = {
        "scene_graph": "scene_graph_summary.json",
        "stage1": "stage1_summary.json",
        "stage2": "stage2_summary.json",
        "aggregate": "summary.json",
        "all": "summary.json",
    }[args.stage]
    print(json.dumps({"summary_path": f"{args.output_dir}/{summary_name}", "summary": payload["summary"]}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
