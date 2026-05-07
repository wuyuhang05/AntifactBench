from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

from counter_real_synth.pipeline import RunConfig, pipeline_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate counter-realistic prompts from scene graphs.")
    parser.add_argument("--scene-graph-dir", default="data/seed_scene_graphs")
    parser.add_argument("--output-dir", default="outputs/counter_real_synth")
    parser.add_argument("--target-successes", type=int, default=64)
    parser.add_argument("--max-attempts", type=int, default=320)
    parser.add_argument(
        "--anchors-per-pack",
        type=int,
        default=3,
        help="Maximum anchors per pack. Actual pack size is sampled with a bias toward 1-2 anchors.",
    )
    parser.add_argument("--model-version", default="gpt5.4")
    parser.add_argument("--num-workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260411)
    parser.add_argument("--generation-max-output-tokens", type=int, default=1200)
    parser.add_argument("--canonicalization-max-output-tokens", type=int, default=3200)
    parser.add_argument("--novelty-mode", choices=("strict", "analogy"), default="strict")
    parser.add_argument("--verification-policy", choices=("strict", "soft"), default="soft")
    parser.add_argument("--analogy-retry-limit", type=int, default=3)
    parser.add_argument("--analogy-replace-count", type=int, default=1)
    parser.add_argument(
        "--exclude-human-source",
        action="store_true",
        help="Filter out anchors whose source caption/anchor text contains people or human body parts.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing output files in output-dir.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = RunConfig(
        scene_graph_dir=Path(args.scene_graph_dir),
        output_dir=Path(args.output_dir),
        target_successes=args.target_successes,
        max_attempts=args.max_attempts,
        anchors_per_pack=args.anchors_per_pack,
        model_version=args.model_version,
        num_workers=args.num_workers,
        seed=args.seed,
        generation_max_output_tokens=args.generation_max_output_tokens,
        canonicalization_max_output_tokens=args.canonicalization_max_output_tokens,
        novelty_mode=args.novelty_mode,
        verification_policy=args.verification_policy,
        analogy_retry_limit=args.analogy_retry_limit,
        analogy_replace_count=args.analogy_replace_count,
        exclude_human_source=args.exclude_human_source,
        resume=args.resume,
    )
    pipeline_run(config)


if __name__ == "__main__":
    main()
