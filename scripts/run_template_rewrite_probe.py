from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import json
import os
import random
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from typing import Any

from counter_real_synth.pipeline import (
    GPTClientFactory,
    anchor_has_human_source,
    canonicalize_prompt_with_retry,
    extract_anchors,
    load_scene_graphs,
    looks_formulaic_prompt_opening,
    prompt_image_description_issue,
    prompt_unrequested_human_issue,
    relaxed_json_load,
    text_tokens,
)


TEMPLATE_REWRITE_SYSTEM = """
You rewrite image prompts by treating the source prompt as a visual transformation template, not as content to copy.

Goal:
- Produce a new image prompt that is far from the source prompt while preserving the abstract visual transformation structure.
- Preserve the structural pattern, not the original nouns.
- The output should still be concrete, visual, and image-generation ready.

Required rewrite operations:
- Use at least two major changes from this list:
  1. noun_pair_substitution: replace the main host/target noun pair with a distant concrete noun pair.
  2. relation_recast: replace the visual relation with a compatible but different relation, such as replacement, transformation, containment, attachment, scale reversal, material swap, unsupported structure, reflection mismatch, or absence.
  3. background_and_ordinary_noun_swap: replace the setting, background, ordinary props, and scene nouns.
  4. material_or_state_shift: change material, texture, physical state, orientation, scale, or inside/outside state.
  5. viewpoint_composition_shift: change camera distance, layout, subject arrangement, or environmental context.

Constraints:
- Do not copy the source prompt's main nouns unless absolutely necessary.
- Do not keep the same surface scene with only small adjective changes.
- Keep exactly one coherent final image, not instructions or analysis.
- Make the altered visual relation explicit and checkable from the image.
- Keep ordinary context brief and concrete.
- Avoid people, human bodies, and studio portraits unless the source template itself is explicitly about people.
- Prefer 1 to 2 sentences, 25 to 75 words.
- The `prompt` field must be a neutral image caption. Do not call the scene impossible, absurd, surreal, weird, strange, abnormal, counter-real, or unrealistic.
- Describe the visual facts directly. Do not add explanatory phrases like "making it clear", "plainly visible", or "unmistakable".

Return one JSON object only:
{
  "prompt": "new English prompt",
  "rewrite_strategy": "short strategy name",
  "template_abstraction": "one short sentence describing the preserved abstract visual structure",
  "replacement_map": {
    "source_host": "string",
    "new_host": "string",
    "source_target": "string",
    "new_target": "string",
    "source_relation": "string",
    "new_relation": "string",
    "source_setting": "string",
    "new_setting": "string"
  },
  "distance_notes": ["short concrete differences from the source prompt"]
}
""".strip()


STRATEGY_HINTS = {
    "noun_pair_substitution": (
        "Prioritize replacing the original host and target nouns with a distant concrete pair. "
        "Also change the background so the new prompt does not feel like a paraphrase."
    ),
    "relation_recast": (
        "Prioritize changing the altered relation type while keeping it visually checkable. "
        "For example, turn replacement into containment, transformation into attachment, or material swap into unsupported structure."
    ),
    "background_object_substitution": (
        "Prioritize replacing the scene context, ordinary props, and non-structural nouns. "
        "The final image should feel like a different scenario with the same abstract visual pattern."
    ),
    "material_state_shift": (
        "Prioritize changing physical state, material, scale, orientation, or inside/outside logic. "
        "The source should function as a structural template only."
    ),
    "max_distance_remix": (
        "Apply noun-pair substitution, relation recast, and background swap together. "
        "Maximize visual and lexical distance while keeping one clear altered visual relation."
    ),
}

COUNTERREAL_CUES = {
    "replace",
    "replacement",
    "replaced",
    "turn",
    "turned",
    "transform",
    "transformed",
    "morph",
    "made",
    "material",
    "inside",
    "contains",
    "filled",
    "attached",
    "connected",
    "floating",
    "inverted",
    "impossible",
    "instead",
    "absence",
    "missing",
    "larger",
    "smaller",
}
FORBIDDEN_PROMPT_TERMS = {
    "impossible",
    "absurd",
    "counter-real",
    "counterreal",
    "surreal",
    "unreal",
    "unrealistic",
    "strange",
    "weird",
    "abnormal",
    "unusual",
    "bizarre",
    "nonsensical",
    "fantastical",
    "unmistakable",
    "plainly",
    "clearly",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate high-distance counter-realistic prompt rewrites from source prompt templates.")
    parser.add_argument("--scene-graph-dir", default="data/seed_scene_graphs")
    parser.add_argument("--output-dir", default="outputs/template_rewrite_probe")
    parser.add_argument("--target-successes", type=int, default=8)
    parser.add_argument("--max-attempts", type=int, default=80)
    parser.add_argument("--model-version", default="gpt5.4")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260427)
    parser.add_argument("--exclude-human-source", action="store_true")
    parser.add_argument("--max-source-token-overlap", type=float, default=0.42)
    parser.add_argument("--min-words", type=int, default=25)
    parser.add_argument("--max-words", type=int, default=80)
    parser.add_argument("--generation-max-output-tokens", type=int, default=1200)
    parser.add_argument("--canonicalization-max-output-tokens", type=int, default=3200)
    parser.add_argument("--skip-canonicalization", action="store_true")
    parser.add_argument("--allow-formulaic-opening", action="store_true")
    parser.add_argument(
        "--require-counterreal-cue",
        action="store_true",
        help="Require one explicit transformation cue word in the final prompt. Disabled by default because final score filtering is the main selector.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only write sampled source templates; do not call the model.")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                rows.append(json.loads(text))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def source_token_overlap(prompt: str, source_caption: str) -> float:
    prompt_tokens = set(text_tokens(prompt))
    source_tokens = set(text_tokens(source_caption))
    if not source_tokens:
        return 0.0
    return len(prompt_tokens & source_tokens) / len(source_tokens)


def has_counterreal_cue(prompt: str) -> bool:
    tokens = set(text_tokens(prompt))
    return bool(tokens & COUNTERREAL_CUES)


def prompt_meta_language_issue(prompt: str) -> str | None:
    normalized = str(prompt or "").lower()
    for term in sorted(FORBIDDEN_PROMPT_TERMS):
        if term in normalized:
            return f"meta_language:{term}"
    if "making the" in normalized and ("clear" in normalized or "visible" in normalized):
        return "meta_language:making_the_relation_clear"
    return None


def validate_prompt(
    *,
    prompt: str,
    source_caption: str,
    prompt_payload: dict[str, Any],
    min_words: int,
    max_words: int,
    max_source_token_overlap: float,
    allow_formulaic_opening: bool,
    require_counterreal_cue: bool,
) -> str | None:
    word_count = len(prompt.split())
    if word_count < min_words:
        return f"too_short:{word_count}"
    if word_count > max_words:
        return f"too_long:{word_count}"
    issue = prompt_image_description_issue(prompt)
    if issue:
        return f"non_visual:{issue}"
    meta_issue = prompt_meta_language_issue(prompt)
    if meta_issue:
        return meta_issue
    if not allow_formulaic_opening and looks_formulaic_prompt_opening(prompt):
        return "formulaic_opening"
    human_issue = prompt_unrequested_human_issue(prompt, prompt_payload)
    if human_issue:
        return f"unrequested_human:{human_issue}"
    overlap = source_token_overlap(prompt, source_caption)
    if overlap > max_source_token_overlap:
        return f"source_overlap:{overlap:.3f}"
    if require_counterreal_cue and not has_counterreal_cue(prompt):
        return "missing_counterreal_cue"
    return None


def build_user_text(*, source_row: dict[str, Any], strategy: str, retry_reason: str | None = None) -> str:
    retry_note = ""
    if retry_reason:
        retry_note = (
            "\nPrevious rewrite was rejected:\n"
            f"- {retry_reason}\n"
            "- Increase semantic distance from the source while using a neutral caption that directly describes the visual relation.\n"
        )
    return (
        "Rewrite the source prompt as a high-distance visual-template transformation.\n"
        f"{retry_note}\n"
        f"Required strategy focus: {strategy}\n"
        f"Strategy hint: {STRATEGY_HINTS[strategy]}\n\n"
        "Source template:\n"
        f"{source_row['source_caption']}\n\n"
        "Extracted visual transformation anchors from this same source graph:\n"
        f"{json.dumps(source_row['anchors'], ensure_ascii=False, indent=2)}\n\n"
        "Remember: use the source as an abstract template. Replace concrete nouns, relation wording, and ordinary scene context aggressively. "
        "The final prompt should sound like a normal image caption, without saying the scene is impossible, absurd, weird, surreal, or counter-real."
    )


def load_source_rows(scene_graph_dir: Path, *, exclude_human_source: bool, seed: int) -> list[dict[str, Any]]:
    graphs = load_scene_graphs(scene_graph_dir)
    primary, _, _ = extract_anchors(graphs)
    anchors_by_graph: dict[str, list[Any]] = {}
    for anchor in primary:
        if exclude_human_source and anchor_has_human_source(anchor):
            continue
        anchors_by_graph.setdefault(anchor.source_graph_id, []).append(anchor)
    graph_by_id = {graph.graph_id: graph for graph in graphs}
    rows = []
    for graph_id, anchors in anchors_by_graph.items():
        graph = graph_by_id.get(graph_id)
        if graph is None or not graph.caption:
            continue
        top_anchors = sorted(anchors, key=lambda item: item.sampling_weight, reverse=True)[:3]
        rows.append(
            {
                "source_graph_id": graph_id,
                "source_caption": graph.caption,
                "anchors": [
                    {
                        "anchor_id": anchor.anchor_id,
                        "anchor_kind": anchor.anchor_kind,
                        "anchor_text": anchor.anchor_text,
                        "host_context": anchor.host_context_label,
                        "target_context": anchor.target_context_label,
                    }
                    for anchor in top_anchors
                ],
                "anchor_pack": {
                    "reference_graph_ids": [graph_id],
                    "generation_brief": " | ".join(f"{anchor.anchor_id}: {anchor.anchor_text}" for anchor in top_anchors),
                    "anchors": [asdict(anchor) for anchor in top_anchors],
                },
            }
        )
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows


def generate_one(
    *,
    attempt_id: int,
    source_row: dict[str, Any],
    strategy: str,
    client_factory: GPTClientFactory,
    args: argparse.Namespace,
) -> dict[str, Any]:
    retry_reason = None
    last_payload: Any = None
    for retry_index in range(3):
        payload, raw_text = client_factory.generate_json_relaxed(
            system_prompt=TEMPLATE_REWRITE_SYSTEM,
            user_text=build_user_text(source_row=source_row, strategy=strategy, retry_reason=retry_reason),
            max_output_tokens=args.generation_max_output_tokens,
        )
        if not isinstance(payload, dict):
            last_payload = raw_text or payload
            retry_reason = "model did not return one JSON object"
            continue
        prompt = str(payload.get("prompt") or "").strip()
        prompt_payload = {
            "generation_brief": source_row["anchor_pack"]["generation_brief"],
            "source_caption_hint": source_row["source_caption"],
            "anchors": [
                {
                    "anchor_text": anchor["anchor_text"],
                    "host_context": anchor["host_context"],
                    "target_context": anchor["target_context"],
                    "source_caption_hint": source_row["source_caption"],
                }
                for anchor in source_row["anchors"]
            ],
        }
        retry_reason = validate_prompt(
            prompt=prompt,
            source_caption=source_row["source_caption"],
            prompt_payload=prompt_payload,
            min_words=args.min_words,
            max_words=args.max_words,
            max_source_token_overlap=args.max_source_token_overlap,
            allow_formulaic_opening=args.allow_formulaic_opening,
            require_counterreal_cue=args.require_counterreal_cue,
        )
        if retry_reason is None:
            canonicalized_graph = None
            canonicalization_payload = None
            if not args.skip_canonicalization:
                from counter_real_synth.prompts import CANONICALIZE_SCENE_GRAPH_SYSTEM, build_canonicalization_user_text

                try:
                    canonicalized_graph, canonicalization_payload = canonicalize_prompt_with_retry(
                        client_factory=client_factory,
                        scene_graph_prompt=CANONICALIZE_SCENE_GRAPH_SYSTEM,
                        build_canonicalization_user_text=build_canonicalization_user_text,
                        prompt=prompt,
                        max_output_tokens=args.canonicalization_max_output_tokens,
                    )
                except Exception as exc:
                    last_payload = payload
                    retry_reason = f"canonicalization_failed:{type(exc).__name__}: {exc}"
                    continue
            return {
                "attempt_id": attempt_id,
                "sample_id": f"sample-{attempt_id:04d}",
                "status": "passed",
                "generated_prompt": prompt,
                "canonicalized_graph": canonicalized_graph,
                "canonicalization_payload": canonicalization_payload,
                "source_caption": source_row["source_caption"],
                "source_graph_id": source_row["source_graph_id"],
                "rewrite_strategy": payload.get("rewrite_strategy") or strategy,
                "requested_strategy": strategy,
                "template_abstraction": payload.get("template_abstraction") or "",
                "replacement_map": payload.get("replacement_map") or {},
                "distance_notes": payload.get("distance_notes") or [],
                "source_token_overlap": round(source_token_overlap(prompt, source_row["source_caption"]), 4),
                "anchor_pack": source_row["anchor_pack"],
                "generation_payload": payload,
            }
        last_payload = payload
    return {
        "attempt_id": attempt_id,
        "sample_id": f"sample-{attempt_id:04d}",
        "status": "failed",
        "error": retry_reason or "unknown_failure",
        "source_caption": source_row["source_caption"],
        "source_graph_id": source_row["source_graph_id"],
        "requested_strategy": strategy,
        "last_payload": last_payload,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    passed_path = output_dir / "passed_samples.jsonl"
    failed_path = output_dir / "failed_attempts.jsonl"
    preview_path = output_dir / "source_template_preview.jsonl"
    summary_path = output_dir / "run_summary.json"
    if not args.resume:
        for path in (passed_path, failed_path, summary_path):
            if path.exists():
                path.unlink()

    source_rows = load_source_rows(
        Path(args.scene_graph_dir),
        exclude_human_source=args.exclude_human_source,
        seed=args.seed,
    )
    with preview_path.open("w", encoding="utf-8") as handle:
        for attempt_id in range(1, args.max_attempts + 1):
            row = source_rows[(attempt_id - 1) % len(source_rows)]
            handle.write(json.dumps({"attempt_id": attempt_id, **row}, ensure_ascii=False) + "\n")

    if args.dry_run:
        print(json.dumps({"source_templates": len(source_rows), "preview_jsonl": str(preview_path)}, ensure_ascii=False, indent=2))
        return

    client_factory = GPTClientFactory(
        model_version=args.model_version,
        credential_name="default",
        generation_max_output_tokens=args.generation_max_output_tokens,
        canonicalization_max_output_tokens=args.canonicalization_max_output_tokens,
    )
    if not client_factory.available():
        raise RuntimeError("GPT client is unavailable. Check BASE_URL and API_KEY environment variables.")

    existing_passes = read_jsonl(passed_path) if args.resume else []
    existing_failures = read_jsonl(failed_path) if args.resume else []
    accepted = len(existing_passes)
    completed = len(existing_passes) + len(existing_failures)
    failed = len(existing_failures)
    started = time.time()
    strategy_names = list(STRATEGY_HINTS)
    max_attempts = args.max_attempts
    completed_attempt_ids = [
        int(row.get("attempt_id") or 0)
        for row in existing_passes + existing_failures
        if int(row.get("attempt_id") or 0) > 0
    ]
    next_attempt = (max(completed_attempt_ids) + 1) if completed_attempt_ids else 1
    futures: dict[Future[dict[str, Any]], int] = {}

    with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as executor:
        while next_attempt <= max_attempts and len(futures) < max(1, args.num_workers) and accepted + len(futures) < args.target_successes + len(futures):
            source_row = source_rows[(next_attempt - 1) % len(source_rows)]
            strategy = strategy_names[(next_attempt - 1) % len(strategy_names)]
            futures[executor.submit(generate_one, attempt_id=next_attempt, source_row=source_row, strategy=strategy, client_factory=client_factory, args=args)] = next_attempt
            next_attempt += 1

        while futures and accepted < args.target_successes:
            done, _ = wait(set(futures), return_when=FIRST_COMPLETED)
            for future in done:
                attempt_id = futures.pop(future)
                completed += 1
                try:
                    row = future.result()
                except Exception as exc:
                    row = {"attempt_id": attempt_id, "sample_id": f"sample-{attempt_id:04d}", "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                if row.get("status") == "passed":
                    append_jsonl(passed_path, row)
                    accepted += 1
                else:
                    append_jsonl(failed_path, row)
                    failed += 1
                print(
                    f"[progress] submitted={next_attempt - 1} completed={completed} "
                    f"accepted={accepted}/{args.target_successes} failed={failed} attempt={attempt_id}",
                    flush=True,
                )
                while next_attempt <= max_attempts and len(futures) < max(1, args.num_workers) and accepted + len(futures) < args.target_successes + len(futures):
                    source_row = source_rows[(next_attempt - 1) % len(source_rows)]
                    strategy = strategy_names[(next_attempt - 1) % len(strategy_names)]
                    futures[executor.submit(generate_one, attempt_id=next_attempt, source_row=source_row, strategy=strategy, client_factory=client_factory, args=args)] = next_attempt
                    next_attempt += 1

    summary = {
        "target_successes": args.target_successes,
        "accepted": accepted,
        "failed": failed,
        "submitted": next_attempt - 1,
        "duration_seconds": time.time() - started,
        "passed_jsonl": str(passed_path),
        "failed_jsonl": str(failed_path),
        "preview_jsonl": str(preview_path),
    }
    write_json(summary_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
