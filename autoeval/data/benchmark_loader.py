from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class BenchmarkRow:
    row_id: int
    testcase_id: str
    caption: str
    img_path: str
    image_path: str
    score: int | str | None
    model: str | None
    raw: dict[str, Any]


def load_jsonl_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def resolve_image_path(jsonl_path: str | Path, img_path: str) -> str:
    return str((Path(jsonl_path).parent / img_path).resolve())


def normalize_score(score: Any) -> int | str | None:
    if score is None:
        return None
    if isinstance(score, bool):
        return int(score)
    if isinstance(score, int):
        return score
    if isinstance(score, float):
        return int(score) if score.is_integer() else str(score)
    text = str(score).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return text


def load_aligned_benchmark_rows(
    *,
    jsonl_path: str | Path,
    scene_graph_dir: str | Path,
    limit_cases: int | None = None,
    max_rows: int | None = None,
) -> list[BenchmarkRow]:
    rows = load_jsonl_rows(jsonl_path)
    ordered_scene_graph_ids = [path.stem for path in sorted(Path(scene_graph_dir).glob("*.json"))]
    row_case_ids = {str(row["testcase_id"]) for row in rows}
    ordered_case_ids = [case_id for case_id in ordered_scene_graph_ids if case_id in row_case_ids]
    if limit_cases is not None:
        selected_case_ids = set(ordered_case_ids[:limit_cases])
    else:
        selected_case_ids = set(ordered_case_ids)

    aligned: list[BenchmarkRow] = []
    for row in rows:
        testcase_id = str(row["testcase_id"])
        if testcase_id not in selected_case_ids:
            continue
        aligned.append(
            BenchmarkRow(
                row_id=int(row["id"]),
                testcase_id=testcase_id,
                caption=str(row["caption"]).strip(),
                img_path=str(row["img_path"]),
                image_path=resolve_image_path(jsonl_path, str(row["img_path"])),
                score=normalize_score(row.get("score")),
                model=row.get("model"),
                raw=row,
            )
        )
    if max_rows is not None:
        aligned = aligned[:max_rows]
    return aligned
