from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Lock
from typing import Any


@dataclass
class GLMOCRResult:
    text: str
    raw_text: str


class GLMOCRInferencer:
    def __init__(
        self,
        model_path: str = "zai-org/GLM-OCR",
        *,
        device: str = "cuda",
        shim_pythonpath: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self._load_lock = Lock()
        self._rpc_lock = Lock()
        self._processor: Any | None = None
        self._model: Any | None = None
        self._worker: subprocess.Popen[str] | None = None
        self._shim_pythonpath = shim_pythonpath or self._default_shim_pythonpath()

    def __del__(self) -> None:  # pragma: no cover - best-effort cleanup
        try:
            self.close()
        except Exception:
            pass

    def infer_ocr(self, image_paths: list[str], *, max_new_tokens: int = 256) -> list[str]:
        if not image_paths:
            return []
        self._ensure_loaded()
        if self._worker is not None:
            return self._infer_via_worker(image_paths=image_paths, max_new_tokens=max_new_tokens)
        outputs: list[str] = []
        for image_path in image_paths:
            outputs.append(self._infer_single(image_path=image_path, max_new_tokens=max_new_tokens))
        return outputs

    def _ensure_loaded(self) -> None:
        if self._processor is not None and self._model is not None:
            return
        with self._load_lock:
            if self._processor is not None and self._model is not None:
                return
            if self._worker is not None and self._worker.poll() is None:
                return
            if self._shim_pythonpath:
                self._worker = self._start_worker()
                return
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self._processor = AutoProcessor.from_pretrained(self.model_path)
            self._model = AutoModelForImageTextToText.from_pretrained(
                pretrained_model_name_or_path=self.model_path,
                torch_dtype="auto",
                device_map="auto",
            )

    def _infer_single(self, *, image_path: str, max_new_tokens: int) -> str:
        assert self._processor is not None
        assert self._model is not None
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "url": image_path,
                    },
                    {
                        "type": "text",
                        "text": "Text Recognition:",
                    },
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        model_device = getattr(self._model, "device", None)
        if model_device is None:
            model_device = next(self._model.parameters()).device
        inputs = inputs.to(model_device)
        inputs.pop("token_type_ids", None)
        generated_ids = self._model.generate(**inputs, max_new_tokens=max_new_tokens)
        prompt_len = inputs["input_ids"].shape[1]
        output_text = self._processor.decode(
            generated_ids[0][prompt_len:],
            skip_special_tokens=True,
        )
        return str(output_text or "").strip()

    def close(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is None:
            return
        if worker.poll() is not None:
            return
        try:
            if worker.stdin is not None:
                worker.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                worker.stdin.flush()
            worker.wait(timeout=5)
        except Exception:
            worker.kill()

    def _default_shim_pythonpath(self) -> str:
        env_path = str(os.environ.get("AUTOEVAL_GLM_OCR_PYTHONPATH", "")).strip()
        if env_path:
            return env_path
        repo_root = Path(__file__).resolve().parents[2]
        candidate = repo_root / "tmp" / "glm_ocr_shim"
        if candidate.is_dir():
            return str(candidate)
        return ""

    def _start_worker(self) -> subprocess.Popen[str]:
        env = os.environ.copy()
        env.setdefault("TRANSFORMERS_VERBOSITY", "error")
        env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        pythonpath_parts = [self._shim_pythonpath] if self._shim_pythonpath else []
        existing_pythonpath = str(env.get("PYTHONPATH", "")).strip()
        if existing_pythonpath:
            pythonpath_parts.append(existing_pythonpath)
        env["PYTHONPATH"] = os.pathsep.join(part for part in pythonpath_parts if part)
        repo_root = str(Path(__file__).resolve().parents[2])
        worker = subprocess.Popen(
            [sys.executable, "-u", "-c", self._worker_program(), self.model_path, self.device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
            cwd=repo_root,
        )
        ready_line = self._read_worker_line(worker)
        try:
            ready_payload = json.loads(ready_line)
        except Exception as exc:
            stderr = self._read_worker_stderr(worker)
            raise RuntimeError(f"GLM-OCR worker returned invalid startup payload: {ready_line} :: {stderr}") from exc
        if ready_payload.get("status") != "ready":
            stderr = self._read_worker_stderr(worker)
            raise RuntimeError(str(ready_payload.get("error") or stderr or "GLM-OCR worker failed to start"))
        return worker

    def _infer_via_worker(self, *, image_paths: list[str], max_new_tokens: int) -> list[str]:
        worker = self._worker
        if worker is None:
            raise RuntimeError("GLM-OCR worker is not initialized.")
        request = {
            "op": "infer",
            "image_paths": image_paths,
            "max_new_tokens": int(max_new_tokens),
        }
        with self._rpc_lock:
            if worker.stdin is None or worker.stdout is None:
                raise RuntimeError("GLM-OCR worker pipes are unavailable.")
            worker.stdin.write(json.dumps(request) + "\n")
            worker.stdin.flush()
            response_line = worker.stdout.readline()
        if not response_line:
            stderr = self._read_worker_stderr(worker)
            raise RuntimeError(f"GLM-OCR worker terminated without a response. {stderr}")
        payload = json.loads(response_line)
        if payload.get("status") != "ok":
            raise RuntimeError(str(payload.get("error") or "GLM-OCR worker inference failed"))
        ocr_results = payload.get("ocr_results")
        if not isinstance(ocr_results, list):
            return []
        return [str(text or "").strip() for text in ocr_results]

    def _read_worker_line(self, worker: subprocess.Popen[str]) -> str:
        if worker.stdout is None:
            raise RuntimeError("GLM-OCR worker stdout pipe is unavailable.")
        line = worker.stdout.readline()
        if line:
            return line
        stderr = self._read_worker_stderr(worker)
        raise RuntimeError(f"GLM-OCR worker exited before emitting readiness. {stderr}")

    def _read_worker_stderr(self, worker: subprocess.Popen[str]) -> str:
        if worker.stderr is None:
            return ""
        try:
            return str(worker.stderr.read() or "").strip()
        except Exception:
            return ""

    def _worker_program(self) -> str:
        return r"""
import json
import sys
import traceback

from transformers import AutoModelForImageTextToText, AutoProcessor


def infer_single(*, processor, model, image_path, max_new_tokens):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "url": image_path},
                {"type": "text", "text": "Text Recognition:"},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    model_device = getattr(model, "device", None)
    if model_device is None:
        model_device = next(model.parameters()).device
    inputs = inputs.to(model_device)
    inputs.pop("token_type_ids", None)
    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    prompt_len = inputs["input_ids"].shape[1]
    output_text = processor.decode(generated_ids[0][prompt_len:], skip_special_tokens=True)
    return str(output_text or "").strip()


def main():
    try:
        model_path = sys.argv[1]
        processor = AutoProcessor.from_pretrained(model_path)
        model = AutoModelForImageTextToText.from_pretrained(
            pretrained_model_name_or_path=model_path,
            torch_dtype="auto",
            device_map="auto",
        )
        print(json.dumps({"status": "ready"}), flush=True)
        for raw_line in sys.stdin:
            raw_line = str(raw_line or "").strip()
            if not raw_line:
                continue
            request = json.loads(raw_line)
            op = request.get("op")
            if op == "shutdown":
                print(json.dumps({"status": "bye"}), flush=True)
                return
            if op != "infer":
                print(json.dumps({"status": "error", "error": f"Unsupported op: {op}"}), flush=True)
                continue
            try:
                image_paths = request.get("image_paths") or []
                max_new_tokens = int(request.get("max_new_tokens", 256))
                outputs = [
                    infer_single(
                        processor=processor,
                        model=model,
                        image_path=str(path),
                        max_new_tokens=max_new_tokens,
                    )
                    for path in image_paths
                ]
                print(json.dumps({"status": "ok", "ocr_results": outputs}, ensure_ascii=False), flush=True)
            except Exception as exc:
                print(
                    json.dumps(
                        {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    except Exception as exc:
            print(
                json.dumps(
                    {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
"""
