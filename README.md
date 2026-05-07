# AntifactBench

This artifact contains the minimal runnable code for two components:

- `autoeval/`: an agentic counterfactual image evaluator, plus VQA and understanding-task utilities.
- `counter_real_synth/` and `scripts/`: synthetic-mined prompt construction, image generation, AutoEval preparation, bad-case rollout, aggregation, and export.

Large historical outputs, model caches, local virtual environments, tests, and data files are intentionally excluded from the git repository. Download the released data from Hugging Face before running the examples below.

## Setup

```bash
cd github_export
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For OpenAI-compatible GPT calls:

```bash
export BASE_URL=<gateway-host>
export API_KEY=<key>
# Optional when your gateway does not expose the standard paths:
# export API_RESPONSES_PATH=/responses
# export API_CHAT_PATH=/chat/completions
# export IMAGE_API_PATH=/v1
# export IMAGE_API_AUTH_HEADER=Api-Key
```

## Layout

- `autoeval/`: stage 1 holistic review, target proposal, bounded stage 2 expert planning, scoring, VQA helpers.
- `prompts/`: prompt templates for stage 1, stage 2, aggregate adjudication, and VQA tasks.
- `counter_real_synth/`: scene-graph mining, anchor extraction, prompt canonicalization, and counter-real prompt synthesis.
- `scripts/`: runnable entrypoints. Each script can be run from the artifact root.
- `configs/config_expert_required.yaml`: default strict config; all local visual experts must be configured before AutoEval runs.
- `configs/config_expert_full_template.yaml`: copyable template for local GroundingDINO/SAM3/Depth/TextExact runs.
- `configs/config_expert_gpt_fallback.yaml`: explicit opt-in API smoke config for environments without local visual experts.

## Data

Benchmark data and seed scene graphs are hosted at:

https://huggingface.co/datasets/AirRain03/AntifactBench

The code expects the downloaded data to be placed under the repository root with this layout:

```text
data/
  seed_scene_graphs/
examples/
  smoke_eval/
    benchmark.jsonl
    images/
    scene_graphs/
```

Recommended setup:

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download AirRain03/AntifactBench \
  --repo-type dataset \
  --local-dir hf_download/AntifactBench \
  --local-dir-use-symlinks False

# If the dataset archive already contains `data/` and `examples/`, copy them to
# the repository root:
cp -a hf_download/AntifactBench/data ./data
cp -a hf_download/AntifactBench/examples ./examples
```

If the downloaded files are organized differently, keep the same target paths expected by the commands:

- synthetic-mined construction reads seed graphs from `data/seed_scene_graphs/`;
- smoke/eval examples read benchmark rows from `examples/smoke_eval/benchmark.jsonl`;
- smoke/eval examples read images from `examples/smoke_eval/images/`;
- smoke/eval examples read scene graphs from `examples/smoke_eval/scene_graphs/`.

`data/`, `examples/`, and `outputs/` are ignored by git on purpose.

## Visual Expert Configuration

AutoEval is strict by default. Agentic evaluation requires these local visual experts to be configured:

- GroundingDINO for open-set grounding boxes.
- SAM3 for mask refinement.
- Depth Anything 3 for depth-relation checks.
- TextExact OCR with a local OCR backend, normally GLM-OCR.

The default config is `configs/config_expert_required.yaml`. It intentionally contains placeholder local paths; replace them before running. If an expert is disabled, a path is missing, or TextExact uses `model_path: gpt_vision` while `runtime.require_visual_experts: true`, startup fails early.

For a local run, copy the template and edit the local paths:

```bash
cp configs/config_expert_full_template.yaml configs/config_expert_local.yaml
```

Then pass it to AutoEval:

```bash
python scripts/run_claim_eval_benchmark.py \
  --jsonl examples/smoke_eval/benchmark.jsonl \
  --scene-graph-dir examples/smoke_eval/scene_graphs \
  --output-dir outputs/smoke_full_experts \
  --debug 1 \
  --max-workers 1 \
  --expert-config configs/config_expert_local.yaml \
  --main-model-version gpt5.4 \
  --planner-model-version gpt5.4 \
  --expert-fallback-model-version gpt5.2 \
  --textual-adjudication
```

Supported required expert config fields:

| Expert | Config section | What it does | Download/setup |
| --- | --- | --- | --- |
| GroundingDINO | `groundingdino` | Open-set box proposals for short object/part phrases. | Install `torch`, `transformers`, then use `model_id: IDEA-Research/grounding-dino-base`. The first run downloads the Hugging Face model through `AutoProcessor.from_pretrained` / `AutoModelForZeroShotObjectDetection.from_pretrained`. |
| SAM3 | `sam3` | Refines boxes into masks with box/point prompts. | Clone Meta's SAM3 repo, install it, and set `repo_path`. Set either `checkpoint_path` to a local checkpoint or `load_from_hf: true` after authenticating to Hugging Face. The code expects `sam3/model_builder.py` and `sam3/model/sam3_image_processor.py` under `repo_path`. |
| Depth Anything 3 | `depth_anything_v3` | Checks depth relations over localized regions. | Clone the Depth Anything 3 repository, install it, and set `repo_path`. The code expects `src/depth_anything_3/api.py`; the model is loaded by `DepthAnything3.from_pretrained(model_id)`, for example `depth-anything/DA3-GIANT-1.1`. |
| TextExact OCR | `text_exact` | Exact OCR/text verification on localized crops. | Use `model_path: zai-org/GLM-OCR` or a local GLM-OCR path. Install a recent `transformers` build; the first run downloads GLM-OCR from Hugging Face unless `model_path` is already a local cache/path. |

Official upstream references: [GroundingDINO base](https://huggingface.co/IDEA-Research/grounding-dino-base), [SAM3](https://github.com/facebookresearch/sam3), Depth Anything 3, and [GLM-OCR](https://huggingface.co/zai-org/GLM-OCR).

Example optional dependency setup:

```bash
# Choose the PyTorch/CUDA wheel that matches your machine.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install transformers accelerate qwen-vl-utils omegaconf

# GroundingDINO prefetch.
python - <<'PY'
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
model_id = "IDEA-Research/grounding-dino-base"
AutoProcessor.from_pretrained(model_id)
AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
PY

# SAM3 local repo. SAM3 may require a newer Python/PyTorch/CUDA stack than the
# base AutoEval environment; use a compatible environment if needed.
mkdir -p external
git clone https://github.com/facebookresearch/sam3.git external/sam3
pip install -e external/sam3
# Authenticate before using gated Hugging Face checkpoints:
# hf auth login

# Depth Anything 3 local repo.
git clone <depth-anything-3-repo-url> external/depth-anything-3
pip install -e external/depth-anything-3

# Required local OCR backend for text_exact.
pip install git+https://github.com/huggingface/transformers.git
python - <<'PY'
from transformers import AutoModelForImageTextToText, AutoProcessor
model_id = "zai-org/GLM-OCR"
AutoProcessor.from_pretrained(model_id)
AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype="auto", device_map="auto")
PY
```

Full expert runs need a GPU setup consistent with the selected local models and their licenses.

Optional GPT fallback mode is only for API smoke tests or constrained environments. It is not the default evaluation setting:

```bash
python scripts/run_claim_eval_benchmark.py \
  --jsonl examples/smoke_eval/benchmark.jsonl \
  --scene-graph-dir examples/smoke_eval/scene_graphs \
  --output-dir outputs/smoke_gpt_fallback \
  --debug 1 \
  --max-workers 1 \
  --expert-config configs/config_expert_gpt_fallback.yaml \
  --main-model-version gpt5.4 \
  --planner-model-version gpt5.4 \
  --expert-fallback-model-version gpt5.2 \
  --textual-adjudication
```

This fallback config sets `runtime.require_visual_experts: false`, disables GroundingDINO/SAM3/Depth, and lets TextExact use GPT vision fallback with `model_path: gpt_vision`.

## Quick Checks

No API key required:

```bash
python -m compileall autoeval prompts counter_real_synth models scripts
python scripts/run_template_rewrite_probe.py \
  --scene-graph-dir data/seed_scene_graphs \
  --output-dir outputs/dryrun_template_rewrite \
  --target-successes 2 \
  --max-attempts 4 \
  --dry-run
```

API-backed single-case evaluator smoke:

```bash
python scripts/run_claim_evaluator.py \
  --scene-graph examples/smoke_eval/scene_graphs/10-user.json \
  --image examples/smoke_eval/images/26013000010_gt.png \
  --output-dir outputs/smoke_single \
  --expert-config configs/config_expert_local.yaml \
  --main-model-version gpt5.4 \
  --planner-model-version gpt5.4 \
  --expert-fallback-model-version gpt5.2 \
  --verbose
```

API-backed benchmark smoke:

```bash
python scripts/run_claim_eval_benchmark.py \
  --jsonl examples/smoke_eval/benchmark.jsonl \
  --scene-graph-dir examples/smoke_eval/scene_graphs \
  --output-dir outputs/smoke_benchmark \
  --debug 1 \
  --max-workers 1 \
  --expert-config configs/config_expert_local.yaml \
  --main-model-version gpt5.4 \
  --planner-model-version gpt5.4 \
  --expert-fallback-model-version gpt5.2 \
  --textual-adjudication \
  --resume
```

## API-Backed End-to-End Smoke

These commands exercise the exported synthetic-mined data path, generated-image preparation, VQA generation/evaluation, detection generation/evaluation, and agentic eval on one generated sample:

```bash
export BASE_URL=<gateway-host>
export API_KEY=<key>

python scripts/run_template_rewrite_probe.py \
  --scene-graph-dir data/seed_scene_graphs \
  --output-dir outputs/live_smoke/template/prompts \
  --target-successes 1 \
  --max-attempts 3 \
  --num-workers 1 \
  --model-version gpt5.4 \
  --generation-max-output-tokens 1200 \
  --canonicalization-max-output-tokens 3200 \
  --allow-formulaic-opening

python scripts/run_gpt_image_batch.py \
  --input-jsonl outputs/live_smoke/template/prompts/passed_samples.jsonl \
  --output-dir outputs/live_smoke/template/images \
  --max-images 1 \
  --max-workers 1 \
  --model gpt-image-1.5 \
  --size 1024x1024 \
  --quality medium \
  --output-format jpeg

python scripts/prepare_autoeval_counterfactual_benchmark.py \
  --passed-jsonl outputs/live_smoke/template/prompts/passed_samples.jsonl \
  --generated-images-jsonl outputs/live_smoke/template/images/generated_images.jsonl \
  --failed-images-jsonl outputs/live_smoke/template/images/failed_images.jsonl \
  --output-root outputs/live_smoke/template/benchmark \
  --limit 1
```

VQA and understanding-task smoke:

```bash
python scripts/run_no_choice_vqa_generation.py \
  --jsonl outputs/live_smoke/template/benchmark/T2I_eval_generated.jsonl \
  --scene-graph-dir outputs/live_smoke/template/benchmark/scene_graphs \
  --output-jsonl outputs/live_smoke/vqa/no_choice_vqa.jsonl \
  --max-questions-per-row 1 \
  --debug 1 \
  --max-workers 1 \
  --model-version gpt5.2 \
  --max-output-tokens 4000 \
  --all-rows

python scripts/run_no_choice_vqa_eval.py \
  --vqa-jsonl outputs/live_smoke/vqa/no_choice_vqa.jsonl \
  --output-dir outputs/live_smoke/vqa/eval \
  --target-backend repo_gpt \
  --model-version gpt5.4 \
  --max-items 1 \
  --max-workers 1 \
  --max-output-tokens 800 \
  --no-semantic-judge

python scripts/run_counterfactual_vqa_generation.py \
  --jsonl outputs/live_smoke/template/benchmark/T2I_eval_generated.jsonl \
  --scene-graph-dir outputs/live_smoke/template/benchmark/scene_graphs \
  --output-jsonl outputs/live_smoke/counterfactual_vqa/vqa.jsonl \
  --max-questions-per-row 1 \
  --debug 1 \
  --max-workers 1 \
  --model-version gpt5.2

python scripts/run_counterfactual_vqa_eval.py \
  --vqa-jsonl outputs/live_smoke/counterfactual_vqa/vqa.jsonl \
  --output-dir outputs/live_smoke/counterfactual_vqa/eval \
  --model-version gpt5.4 \
  --max-items 1 \
  --max-workers 1

python scripts/run_counterfactual_detection_generation.py \
  --jsonl outputs/live_smoke/template/benchmark/T2I_eval_generated.jsonl \
  --scene-graph-dir outputs/live_smoke/template/benchmark/scene_graphs \
  --output-jsonl outputs/live_smoke/detection/claims.jsonl \
  --max-pairs-per-row 1 \
  --debug 1 \
  --max-workers 1 \
  --model-version gpt5.2 \
  --all-rows

python scripts/run_counterfactual_detection_eval.py \
  --claims-jsonl outputs/live_smoke/detection/claims.jsonl \
  --output-dir outputs/live_smoke/detection/eval \
  --model-version gpt5.4 \
  --max-items 2 \
  --max-workers 1
```

Agentic eval smoke:

```bash
python scripts/run_claim_eval_benchmark.py \
  --jsonl outputs/live_smoke/template/benchmark/T2I_eval_generated.jsonl \
  --scene-graph-dir outputs/live_smoke/template/benchmark/scene_graphs \
  --output-dir outputs/live_smoke/eval \
  --debug 1 \
  --max-workers 1 \
  --max-targets 1 \
  --expert-config configs/config_expert_local.yaml \
  --main-model-version gpt5.4 \
  --planner-model-version gpt5.4 \
  --expert-fallback-model-version gpt5.2 \
  --textual-adjudication
```

## AutoEval Entrypoints

`scripts/run_claim_evaluator.py` evaluates one image/scene-graph pair.

Key args:

- `--scene-graph`: scene graph JSON.
- `--image`: image path.
- `--output-dir`: stage artifacts and `final_report.json`.
- `--expert-config`: usually your configured local copy, for example `configs/config_expert_local.yaml`.
- `--main-model-version`, `--planner-model-version`, `--expert-fallback-model-version`: keys from `models/api/gpt.py`.
- `--max-targets`: number of verification targets kept after stage 1.
`scripts/run_claim_eval_benchmark.py` evaluates JSONL benchmark rows.

Key args:

- `--jsonl`: rows with `id`, `testcase_id`, `caption`, `img_path`, `score`, `model`.
- `--scene-graph-dir`: directory containing `<testcase_id>.json`.
- `--stage`: `all`, `scene_graph`, `stage1`, `stage2`, or `aggregate`.
- `--debug` or `--max-rows`: small-run limits.
- `--resume`: reuse successful existing case outputs.
- `--max-workers`: concurrent cases.
- `--textual-adjudication`: add aggregate-time four-way textual label.

VQA/understanding scripts:

- `run_no_choice_vqa_generation.py`: generate no-choice VQA JSONL from benchmark rows and scene graphs.
- `run_no_choice_vqa_eval.py`: evaluate no-choice VQA with `--target-backend repo_gpt`, `openai_compat`, `transformers_glm`, or `transformers_vlm`.
- `run_counterfactual_vqa_generation.py` and `run_counterfactual_vqa_eval.py`: text-grounded counterfactual VQA generation/eval.
- `run_counterfactual_detection_generation.py` and `run_counterfactual_detection_eval.py`: balanced true/false counterfactual claim generation/eval.
- `run_finalize_no_choice_vqa_result.py`: package an eval run into `result.json` and update a benchmark manifest.

## Synthetic-Mined Pipeline

Minimal prompt mining:

```bash
python scripts/run_template_rewrite_probe.py \
  --scene-graph-dir data/seed_scene_graphs \
  --output-dir outputs/template_rewrite/prompts \
  --target-successes 3200 \
  --max-attempts 12000 \
  --num-workers 8 \
  --model-version gpt5.4 \
  --resume
```

Baseline image generation:

```bash
python scripts/run_gpt_image_batch.py \
  --input-jsonl outputs/template_rewrite/prompts/passed_samples.jsonl \
  --output-dir outputs/template_rewrite/images \
  --max-images 3200 \
  --max-workers 8 \
  --model gpt-image-1.5 \
  --size 1024x1024 \
  --quality medium \
  --output-format jpeg \
  --resume
```

Prepare generated images for AutoEval:

```bash
python scripts/prepare_autoeval_counterfactual_benchmark.py \
  --passed-jsonl outputs/template_rewrite/prompts/passed_samples.jsonl \
  --generated-images-jsonl outputs/template_rewrite/images/generated_images.jsonl \
  --failed-images-jsonl outputs/template_rewrite/images/failed_images.jsonl \
  --output-root outputs/template_rewrite/benchmark
```

Run baseline AutoEval, then enrich cases:

```bash
python scripts/run_claim_eval_benchmark.py \
  --jsonl outputs/template_rewrite/benchmark/T2I_eval_generated.jsonl \
  --scene-graph-dir outputs/template_rewrite/benchmark/scene_graphs \
  --output-dir outputs/template_rewrite/eval \
  --max-workers 16 \
  --expert-config configs/config_expert_local.yaml \
  --main-model-version gpt5.4 \
  --planner-model-version gpt5.4 \
  --expert-fallback-model-version gpt5.2 \
  --textual-adjudication \
  --resume

python scripts/select_autoeval_counterfactual_cases.py \
  --summary-json outputs/template_rewrite/eval/summary.json \
  --benchmark-jsonl outputs/template_rewrite/benchmark/T2I_eval_generated.jsonl \
  --output-prefix outputs/template_rewrite/eval/summary
```

Feedback-guided rollout and multisample aggregation:

```bash
python scripts/run_feedback_guided_badcase_pipeline.py \
  --stage all \
  --output-root outputs/feedback_guided \
  --passed-jsonl outputs/template_rewrite/prompts/passed_samples.jsonl \
  --baseline-enriched-jsonl outputs/template_rewrite/eval/summary_enriched_cases.jsonl \
  --autoeval-root scripts \
  --expert-config configs/config_expert_local.yaml \
  --exact-repeats 2 \
  --micro-variant-count 6 \
  --micro-prompt-source llm \
  --max-workers 8 \
  --eval-max-workers 16 \
  --resume
```

Final hard-but-solved selection and clean dataset export:

```bash
python scripts/select_hard_but_solved_cases.py \
  --summary-json outputs/feedback_guided/eval/summary.json \
  --benchmark-jsonl outputs/feedback_guided/benchmark/T2I_eval_generated.jsonl \
  --baseline-enriched-jsonl outputs/template_rewrite/eval/summary_enriched_cases.jsonl \
  --preset broad_c \
  --target-count 300 \
  --output-prefix outputs/feedback_guided/aggregate/hard_but_solved_broad_c

python scripts/export_broad_c_dataset.py \
  --cases-jsonl outputs/feedback_guided/aggregate/hard_but_solved_broad_c_cases.jsonl \
  --cases-report outputs/feedback_guided/aggregate/hard_but_solved_broad_c_report.json \
  --eval-summary outputs/feedback_guided/eval/summary.json \
  --benchmark-jsonl outputs/feedback_guided/benchmark/T2I_eval_generated.jsonl \
  --output-dir outputs/synthetic_mined_export \
  --copy-images
```
