from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
from pathlib import Path

from autoeval.common.config_loader import load_visual_expert_runtime_config
from autoeval.llm.gpt_client import validate_model_version_key
from autoeval.main.pipeline import HolisticTargetEvaluationPipeline, PipelineConfig, infer_default_scene_graph


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the holistic-first counterfactual evaluator.")
    parser.add_argument(
        "--scene-graph",
        default=infer_default_scene_graph(),
        help="Path to a scene graph JSON file.",
    )
    parser.add_argument(
        "--scene-graph-dir",
        default=None,
        help="Optional directory of scene graph JSON files. When set, --scene-graph is ignored.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Number of files to evaluate from --scene-graph-dir.",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Image path for the case being evaluated.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/holistic_counterfactual_eval_single",
        help="Directory to store stage-wise outputs and final reports.",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=6,
        help="Maximum number of stage 1 verification targets to keep.",
    )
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
        "--indent",
        type=int,
        default=2,
        help="JSON indentation for the printed report.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print realtime Stage 1 / Stage 2 progress logs to stderr.",
    )
    parser.add_argument(
        "--expert-config",
        default=None,
        help="Path to config_expert.yaml. Defaults to the repository root config_expert.yaml.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    main_model_version = validate_model_version_key(args.main_model_version)
    planner_model_version = validate_model_version_key(args.planner_model_version)
    expert_fallback_model_version = validate_model_version_key(args.expert_fallback_model_version)
    visual_expert_runtime, controller_budgets, _, expert_config_path = load_visual_expert_runtime_config(args.expert_config)
    pipeline = HolisticTargetEvaluationPipeline(
        PipelineConfig(
            output_root=args.output_dir,
            expert_config_path=expert_config_path,
            max_targets=args.max_targets,
            main_model_version=main_model_version,
            verbose=args.verbose,
            planner_model_version=planner_model_version,
            expert_fallback_model_version=expert_fallback_model_version,
            controller_budgets=controller_budgets,
            visual_expert_runtime=visual_expert_runtime,
        )
    )
    if args.scene_graph_dir:
        scene_graph_paths = [str(path) for path in sorted(Path(args.scene_graph_dir).glob("*.json"))[: args.limit]]
        artifacts = [
            pipeline.run(scene_graph_path=scene_graph_path, image_ref=args.image)
            for scene_graph_path in scene_graph_paths
        ]
        payload = {
            "runs": [item.report for item in artifacts],
            "metadata": {
                "scene_graph_dir": args.scene_graph_dir,
                "count": len(artifacts),
                "output_dir": args.output_dir,
            },
        }
    else:
        artifacts = pipeline.run(scene_graph_path=args.scene_graph, image_ref=args.image)
        payload = artifacts.report
    print(json.dumps(payload, indent=args.indent, ensure_ascii=True))


if __name__ == "__main__":
    main()
