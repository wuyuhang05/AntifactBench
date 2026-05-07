from __future__ import annotations

import _bootstrap  # noqa: F401

import argparse
import csv
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_ROOT = Path("outputs/feedback_guided_template_rewrite_full300_20260427")
DEFAULT_OUTPUT = Path("outputs/broad_c_hard_but_solved_export_20260430")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export broad_c hard-but-solved cases into a clean standalone folder.")
    parser.add_argument("--cases-jsonl", default=str(DEFAULT_ROOT / "aggregate" / "hard_but_solved_broad_c_cases.jsonl"))
    parser.add_argument("--cases-report", default=str(DEFAULT_ROOT / "aggregate" / "hard_but_solved_broad_c_report.json"))
    parser.add_argument("--eval-summary", default=str(DEFAULT_ROOT / "eval" / "summary.json"))
    parser.add_argument("--benchmark-jsonl", default=str(DEFAULT_ROOT / "benchmark" / "T2I_eval_generated.jsonl"))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--copy-images", action="store_true", help="Copy image bytes instead of hardlinking when possible.")
    return parser.parse_args()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def label(value: Any) -> str:
    return str(value or "").strip().upper()


def rel(path: Path | str | None, start: Path) -> str:
    if not path:
        return ""
    path_obj = Path(path)
    if not path_obj.is_absolute():
        path_obj = path_obj.resolve()
    return Path(os.path.relpath(path_obj, start=start)).as_posix()


def link_or_copy(src: Path, dst: Path, *, copy_images: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        try:
            if src.samefile(dst):
                return
        except OSError:
            pass
        dst.unlink()
    if copy_images:
        shutil.copy2(src, dst)
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def is_exact(record: dict[str, Any]) -> bool:
    return "EXACT" in {
        label(record.get("aggregate_label")),
        label(record.get("textual_adjudication_human_label")),
        label(record.get("textual_adjudication_strict_label")),
    }


def build_export(args: argparse.Namespace) -> dict[str, Any]:
    cases_path = Path(args.cases_jsonl).resolve()
    report_path = Path(args.cases_report).resolve()
    eval_summary_path = Path(args.eval_summary).resolve()
    benchmark_path = Path(args.benchmark_jsonl).resolve()
    output_dir = Path(args.output_dir).resolve()

    cases = read_jsonl(cases_path)
    selected_ids = {str(row["testcase_id"]) for row in cases}
    cases_by_id = {str(row["testcase_id"]): row for row in cases}

    benchmark_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    benchmark_by_case: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(benchmark_path):
        testcase_id = str(row.get("testcase_id") or "")
        row_id = safe_int(row.get("id"))
        if testcase_id not in selected_ids:
            continue
        benchmark_by_key[(testcase_id, row_id)] = row
        benchmark_by_case.setdefault(testcase_id, []).append(row)

    eval_payload = read_json(eval_summary_path)
    eval_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    eval_by_case: dict[str, list[dict[str, Any]]] = {}
    for record in eval_payload.get("records", []):
        testcase_id = str(record.get("testcase_id") or "")
        row_id = safe_int(record.get("row_id"))
        if testcase_id not in selected_ids:
            continue
        eval_by_key[(testcase_id, row_id)] = record
        eval_by_case.setdefault(testcase_id, []).append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "source").mkdir(exist_ok=True)
    shutil.copy2(cases_path, output_dir / "source" / "hard_but_solved_broad_c_cases.jsonl")
    if report_path.exists():
        shutil.copy2(report_path, output_dir / "source" / "hard_but_solved_broad_c_report.json")

    case_rows: list[dict[str, Any]] = []
    variant_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    for rank, case in enumerate(cases, 1):
        testcase_id = str(case["testcase_id"])
        case_dir = output_dir / "cases" / testcase_id
        variants_dir = case_dir / "variants"
        reports_dir = case_dir / "eval_reports"
        case_dir.mkdir(parents=True, exist_ok=True)
        variants_dir.mkdir(exist_ok=True)
        reports_dir.mkdir(exist_ok=True)

        records = sorted(eval_by_case.get(testcase_id, []), key=lambda item: safe_int(item.get("row_id")))
        variant_entries: list[dict[str, Any]] = []
        best_row_id = safe_int(case.get("best_row_id"), default=-1)
        best_entry: dict[str, Any] | None = None

        for record in records:
            row_id = safe_int(record.get("row_id"))
            benchmark = benchmark_by_key.get((testcase_id, row_id), {})
            generation_id = str(benchmark.get("generation_id") or Path(str(record.get("img_path") or "")).stem)
            source_image = Path(str(benchmark.get("source_image_path") or record.get("img_path") or ""))
            if not source_image.exists():
                source_image = Path(str(record.get("img_path") or ""))
            suffix = source_image.suffix if source_image.suffix else ".jpeg"
            variant_image = variants_dir / f"{generation_id}{suffix}"
            if source_image.exists():
                link_or_copy(source_image, variant_image, copy_images=bool(args.copy_images))

            is_best = row_id == best_row_id
            if is_best and source_image.exists():
                link_or_copy(source_image, case_dir / f"best_image{suffix}", copy_images=bool(args.copy_images))

            source_report = Path(str(record.get("output_dir") or "")) / "final_report.json"
            report_dst = ""
            if source_report.exists():
                target_report = reports_dir / f"{generation_id}_final_report.json"
                link_or_copy(source_report, target_report, copy_images=True)
                report_dst = rel(target_report, output_dir)

            final_score = safe_float(record.get("final_score"))
            variant = {
                "testcase_id": testcase_id,
                "rank": rank,
                "row_id": row_id,
                "generation_id": generation_id,
                "variant_index": benchmark.get("variant_index"),
                "rollout_strategy": benchmark.get("rollout_strategy", ""),
                "prompt_variant_type": benchmark.get("prompt_variant_type", ""),
                "generation_prompt": benchmark.get("generation_prompt", ""),
                "base_prompt": benchmark.get("base_prompt", case.get("prompt", "")),
                "micro_hints": benchmark.get("micro_hints", []),
                "is_best": is_best,
                "is_exact_any": is_exact(record),
                "final_score": final_score,
                "aggregate_label": record.get("aggregate_label", ""),
                "aggregate_rating": record.get("aggregate_rating"),
                "human_label": record.get("textual_adjudication_human_label", ""),
                "human_rating": record.get("textual_adjudication_human_rating"),
                "human_confidence": safe_float(record.get("textual_adjudication_human_confidence")),
                "strict_label": record.get("textual_adjudication_strict_label", ""),
                "strict_rating": record.get("textual_adjudication_strict_rating"),
                "strict_confidence": safe_float(record.get("textual_adjudication_strict_confidence")),
                "summary_verdict": record.get("summary_verdict", ""),
                "is_error": bool(record.get("is_error")),
                "image_path": rel(variant_image, output_dir) if variant_image.exists() else "",
                "source_image_path": str(source_image) if source_image.exists() else "",
                "eval_output_dir": record.get("output_dir", ""),
                "eval_final_report": report_dst,
            }
            variant_entries.append(variant)
            variant_rows.append(variant)
            if is_best:
                best_entry = variant

        if best_entry is None and variant_entries:
            best_entry = max(variant_entries, key=lambda item: item.get("final_score") or -1.0)

        case_summary = {
            "rank": rank,
            "testcase_id": testcase_id,
            "prompt": case.get("prompt", ""),
            "best_generation_id": case.get("best_generation_id", ""),
            "best_row_id": case.get("best_row_id"),
            "best_variant_kind": case.get("best_variant_kind", ""),
            "best_prompt_variant_type": case.get("best_prompt_variant_type", ""),
            "best_score": case.get("best_score"),
            "best_aggregate_label": case.get("best_aggregate_label", ""),
            "best_human_label": case.get("best_human_label", ""),
            "best_strict_label": case.get("best_strict_label", ""),
            "variant_count": case.get("variant_count"),
            "valid_variant_count": case.get("valid_variant_count"),
            "solved_variant_count": case.get("solved_variant_count"),
            "bad_human_count": case.get("bad_human_count"),
            "bad_human_fraction": case.get("bad_human_fraction"),
            "mean_score": case.get("mean_score"),
            "median_score": case.get("median_score"),
            "min_score": case.get("min_score"),
            "max_score": case.get("max_score"),
            "score_std": case.get("score_std"),
            "prior_eval_label": case.get("prior_eval_label"),
            "prior_eval_score": case.get("prior_eval_score"),
            "best_image": best_entry.get("image_path") if best_entry else "",
            "case_dir": rel(case_dir, output_dir),
        }
        case_rows.append(case_summary)
        manifest_rows.append({**case_summary, "variants": variant_entries})

        write_jsonl(case_dir / "variants.jsonl", variant_entries)
        (case_dir / "case.json").write_text(
            json.dumps({**case_summary, "variants": variant_entries}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    write_jsonl(output_dir / "cases.jsonl", manifest_rows)
    write_jsonl(output_dir / "variant_scores.jsonl", variant_rows)
    write_csv(
        output_dir / "cases.csv",
        case_rows,
        [
            "rank",
            "testcase_id",
            "prompt",
            "best_generation_id",
            "best_row_id",
            "best_variant_kind",
            "best_prompt_variant_type",
            "best_score",
            "best_aggregate_label",
            "best_human_label",
            "best_strict_label",
            "variant_count",
            "valid_variant_count",
            "solved_variant_count",
            "bad_human_count",
            "bad_human_fraction",
            "mean_score",
            "median_score",
            "min_score",
            "max_score",
            "score_std",
            "prior_eval_label",
            "prior_eval_score",
            "best_image",
            "case_dir",
        ],
    )
    write_csv(
        output_dir / "variant_scores.csv",
        variant_rows,
        [
            "testcase_id",
            "rank",
            "row_id",
            "generation_id",
            "variant_index",
            "rollout_strategy",
            "prompt_variant_type",
            "is_best",
            "is_exact_any",
            "final_score",
            "aggregate_label",
            "aggregate_rating",
            "human_label",
            "human_rating",
            "human_confidence",
            "strict_label",
            "strict_rating",
            "strict_confidence",
            "summary_verdict",
            "is_error",
            "image_path",
            "eval_final_report",
            "generation_prompt",
            "base_prompt",
            "source_image_path",
            "eval_output_dir",
        ],
    )

    metadata = {
        "name": "broad_c_hard_but_solved_export",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "preset": "broad_c",
        "case_count": len(case_rows),
        "variant_count": len(variant_rows),
        "source_cases_jsonl": str(cases_path),
        "source_eval_summary": str(eval_summary_path),
        "source_benchmark_jsonl": str(benchmark_path),
        "output_dir": str(output_dir),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    write_readme(output_dir, metadata)
    write_viewer(output_dir, manifest_rows, metadata)
    return metadata


def write_readme(output_dir: Path, metadata: dict[str, Any]) -> None:
    text = f"""# broad_c hard-but-solved export

Generated at: {metadata["generated_at"]}

This folder contains only cases selected by the `broad_c` preset.

## Files

- `cases.csv`: one row per prompt/case with summary scores and the best image path.
- `cases.jsonl`: one JSON object per prompt/case, including all variant records.
- `variant_scores.csv`: one row per generated image variant with evaluator score and labels.
- `variant_scores.jsonl`: JSONL version of `variant_scores.csv`.
- `index.html`: local visual browser for prompt, best image, other images, and scores.
- `cases/<testcase_id>/best_image.jpeg`: best image chosen by the `broad_c` final selection.
- `cases/<testcase_id>/variants/*.jpeg`: all generated images for that prompt.
- `cases/<testcase_id>/eval_reports/*_final_report.json`: evaluator final report for each generated image when available.
- `source/`: original broad_c selection source files.

## Score Fields

- `final_score`: evaluator aggregate numeric score for a generated image.
- `aggregate_label`: AutoEval aggregate label.
- `human_label`: textual adjudication label using the human-facing rubric.
- `strict_label`: textual adjudication label using the strict rubric.
- `is_best`: this variant is the best image selected for the case.
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def write_viewer(output_dir: Path, cases: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    payload = {"metadata": metadata, "cases": cases}
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.replace("__DATA__", data_json)
    (output_dir / "index.html").write_text(html, encoding="utf-8")


HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>broad_c hard-but-solved export</title>
  <style>
    :root {
      --bg: #f0eadc;
      --panel: rgba(255, 252, 244, 0.88);
      --ink: #161d1a;
      --muted: #69716c;
      --line: rgba(22, 29, 26, 0.14);
      --green: #236f4e;
      --red: #a64232;
      --amber: #b07521;
      --blue: #315f82;
      --shadow: 0 18px 52px rgba(62, 47, 25, 0.14);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at 0% 0%, rgba(176,117,33,.23), transparent 34rem),
        radial-gradient(circle at 100% 8%, rgba(49,95,130,.18), transparent 32rem),
        linear-gradient(135deg, var(--bg), #e7dbc5 65%, #ddcdae);
      font-family: "Avenir Next", "Gill Sans", "Trebuchet MS", sans-serif;
    }
    header {
      padding: 34px clamp(18px, 4vw, 54px) 18px;
      display: grid;
      grid-template-columns: minmax(0, 1.25fr) minmax(280px, 0.75fr);
      gap: 22px;
      align-items: end;
    }
    h1 {
      margin: 0;
      font-family: "Iowan Old Style", "Palatino Linotype", Georgia, serif;
      font-size: clamp(38px, 6vw, 78px);
      line-height: .92;
      letter-spacing: -.055em;
    }
    .subtitle { margin: 14px 0 0; max-width: 820px; color: var(--muted); line-height: 1.55; }
    .summary, .card {
      border: 1px solid var(--line);
      border-radius: 28px;
      background: var(--panel);
      box-shadow: var(--shadow);
      backdrop-filter: blur(12px);
    }
    .summary { padding: 18px; }
    .metrics { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
    .metric { border: 1px solid var(--line); border-radius: 18px; background: rgba(255,255,255,.42); padding: 13px; }
    .value { font-family: "Iowan Old Style", Georgia, serif; font-size: 30px; line-height: 1; letter-spacing: -.04em; }
    .label { margin-top: 7px; color: var(--muted); font-size: 11px; letter-spacing: .11em; text-transform: uppercase; }
    .toolbar {
      position: sticky; top: 0; z-index: 10;
      display: grid; grid-template-columns: minmax(220px, 1fr) 165px 145px;
      gap: 10px; padding: 12px clamp(18px, 4vw, 54px);
      border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
      background: rgba(240, 234, 220, .88); backdrop-filter: blur(18px);
    }
    input, select {
      width: 100%; border: 1px solid var(--line); border-radius: 999px;
      background: rgba(255,252,244,.94); color: var(--ink); font: inherit;
      padding: 11px 14px; outline: none;
    }
    main { padding: 22px clamp(18px, 4vw, 54px) 72px; }
    .count-line { color: var(--muted); font-size: 13px; margin: 0 0 18px; }
    .grid { display: grid; gap: 18px; }
    .card { overflow: hidden; }
    .case-head { padding: 18px; border-bottom: 1px solid var(--line); }
    .title-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 10px; }
    .case-id { font-size: 20px; font-weight: 850; letter-spacing: -.02em; }
    .chip {
      display: inline-flex; align-items: center; gap: 5px; padding: 6px 9px;
      border: 1px solid var(--line); border-radius: 999px; background: rgba(255,255,255,.45);
      color: var(--muted); font-size: 12px; white-space: nowrap;
    }
    .chip strong { color: var(--ink); }
    .green strong { color: var(--green); } .red strong { color: var(--red); } .amber strong { color: var(--amber); }
    .prompt { margin: 0; line-height: 1.55; font-size: 15px; }
    .images { display: grid; grid-template-columns: 1.25fr 1.75fr; gap: 14px; padding: 18px; }
    .best, .variant {
      border: 1px solid var(--line); border-radius: 22px; background: rgba(255,255,255,.36); overflow: hidden;
    }
    .image-wrap { position: relative; aspect-ratio: 1 / 1; background: #d9cdb7; overflow: hidden; }
    .image-wrap img { width: 100%; height: 100%; display: block; object-fit: cover; }
    .badge {
      position: absolute; left: 9px; top: 9px; padding: 5px 8px; border-radius: 999px;
      color: #fff9ed; background: rgba(22,29,26,.82); font-size: 12px; font-weight: 850;
    }
    .variant-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; }
    .variant.best-variant { outline: 2px solid rgba(35,111,78,.55); }
    .body { padding: 10px; }
    .small { color: var(--muted); font-size: 12px; line-height: 1.4; }
    .variant-prompt { margin-top: 6px; max-height: 4.2em; overflow: auto; }
    a { color: var(--blue); text-decoration: none; border-bottom: 1px solid rgba(49,95,130,.35); }
    @media (max-width: 1100px) { header, .images { grid-template-columns: 1fr; } .variant-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
    @media (max-width: 680px) { .toolbar { grid-template-columns: 1fr; } .variant-grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <section>
      <h1>broad_c hard-but-solved</h1>
      <p class="subtitle">只包含 broad_c 最终入选 case。每张卡左边是 best image，右边是同一 prompt 的全部 repeat / micro-prompt variant，以及 evaluator 分数和标签。</p>
    </section>
    <aside class="summary"><div class="metrics" id="metrics"></div></aside>
  </header>
  <section class="toolbar">
    <input id="search" placeholder="Search sample id / prompt / variant type">
    <select id="filter">
      <option value="all">All cases</option>
      <option value="exact">Best is EXACT</option>
      <option value="highbad">bad fraction >= .75</option>
    </select>
    <select id="sort">
      <option value="rank">Rank</option>
      <option value="best">Best score desc</option>
      <option value="mean">Mean score asc</option>
      <option value="bad">Bad fraction desc</option>
    </select>
  </section>
  <main>
    <p class="count-line" id="countLine"></p>
    <section class="grid" id="cards"></section>
  </main>
  <script>
    const DATA = __DATA__;
    const state = { query: "", filter: "all", sort: "rank" };
    const text = v => v === null || v === undefined ? "" : String(v);
    const esc = v => text(v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#039;");
    const num = (v, d=3) => v === null || v === undefined || v === "" ? "NA" : Number(v).toFixed(d);
    const chip = (k, v, cls="") => `<span class="chip ${cls}">${esc(k)} <strong>${esc(v)}</strong></span>`;
    function renderMetrics() {
      const m = DATA.metadata;
      const metrics = [["Cases", m.case_count], ["Variants", m.variant_count], ["Preset", m.preset], ["Generated", m.generated_at]];
      document.getElementById("metrics").innerHTML = metrics.map(([k,v]) => `<div class="metric"><div class="value">${esc(v)}</div><div class="label">${esc(k)}</div></div>`).join("");
    }
    function matches(c) {
      const q = state.query.toLowerCase();
      const qOk = !q || [c.testcase_id, c.prompt, c.best_prompt_variant_type, ...(c.variants || []).map(v => `${v.generation_id} ${v.prompt_variant_type} ${v.generation_prompt}`)].some(v => text(v).toLowerCase().includes(q));
      if (!qOk) return false;
      if (state.filter === "exact") return text(c.best_human_label).toUpperCase() === "EXACT" || text(c.best_strict_label).toUpperCase() === "EXACT";
      if (state.filter === "highbad") return Number(c.bad_human_fraction || 0) >= .75;
      return true;
    }
    function sortCases(items) {
      const arr = [...items];
      if (state.sort === "best") arr.sort((a,b) => Number(b.best_score || -1) - Number(a.best_score || -1));
      else if (state.sort === "mean") arr.sort((a,b) => Number(a.mean_score || 99) - Number(b.mean_score || 99));
      else if (state.sort === "bad") arr.sort((a,b) => Number(b.bad_human_fraction || 0) - Number(a.bad_human_fraction || 0));
      else arr.sort((a,b) => Number(a.rank) - Number(b.rank));
      return arr;
    }
    function variantHtml(v) {
      const cls = v.is_best ? "variant best-variant" : "variant";
      return `<article class="${cls}">
        <div class="image-wrap">
          ${v.image_path ? `<img loading="lazy" src="${esc(v.image_path)}">` : ""}
          <span class="badge">${v.is_best ? "BEST " : ""}${esc(v.generation_id)}</span>
        </div>
        <div class="body">
          <div>${chip("score", num(v.final_score), v.is_best ? "green" : "")}</div>
          <div style="margin-top:6px">${chip("agg", v.aggregate_label || "NA")} ${chip("human", v.human_label || "NA")} ${chip("strict", v.strict_label || "NA")}</div>
          <div class="small" style="margin-top:7px">${esc(v.rollout_strategy)} / ${esc(v.prompt_variant_type || "base")}</div>
          <div class="small variant-prompt">${esc(v.generation_prompt || "")}</div>
          ${v.eval_final_report ? `<div class="small" style="margin-top:7px"><a href="${esc(v.eval_final_report)}" target="_blank">eval report</a></div>` : ""}
        </div>
      </article>`;
    }
    function cardHtml(c) {
      const best = (c.variants || []).find(v => v.is_best) || (c.variants || [])[0] || {};
      return `<article class="card">
        <div class="case-head">
          <div class="title-row">
            <span class="case-id">#${esc(c.rank)} ${esc(c.testcase_id)}</span>
            ${chip("best", num(c.best_score), "green")}
            ${chip("mean", num(c.mean_score))}
            ${chip("bad", num(c.bad_human_fraction, 3), Number(c.bad_human_fraction || 0) >= .75 ? "red" : "amber")}
            ${chip("best type", c.best_prompt_variant_type || "NA")}
          </div>
          <p class="prompt">${esc(c.prompt)}</p>
        </div>
        <div class="images">
          <section class="best">
            <div class="image-wrap">${best.image_path ? `<img loading="lazy" src="${esc(best.image_path)}">` : ""}<span class="badge">BEST IMAGE</span></div>
            <div class="body">
              <div>${chip("score", num(best.final_score), "green")} ${chip("human", best.human_label || "NA")} ${chip("strict", best.strict_label || "NA")}</div>
              <div class="small" style="margin-top:8px">${esc(best.generation_prompt || c.prompt)}</div>
            </div>
          </section>
          <section class="variant-grid">${(c.variants || []).map(variantHtml).join("")}</section>
        </div>
      </article>`;
    }
    function render() {
      const items = sortCases(DATA.cases.filter(matches));
      document.getElementById("countLine").textContent = `Showing ${items.length} / ${DATA.metadata.case_count} cases.`;
      document.getElementById("cards").innerHTML = items.map(cardHtml).join("");
    }
    document.getElementById("search").addEventListener("input", e => { state.query = e.target.value.trim(); render(); });
    document.getElementById("filter").addEventListener("change", e => { state.filter = e.target.value; render(); });
    document.getElementById("sort").addEventListener("change", e => { state.sort = e.target.value; render(); });
    renderMetrics(); render();
  </script>
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    metadata = build_export(args)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
