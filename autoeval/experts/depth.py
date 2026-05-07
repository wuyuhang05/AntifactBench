from __future__ import annotations

import importlib
import importlib.util
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from autoeval.experts.base import ExpertOutcome, VisualExpertSpec, normalize_bbox
from autoeval.stage1.schemas import DepthQuery


def _binary_mask(mask_path: str | Path, *, target_size: tuple[int, int] | None = None) -> np.ndarray | None:
    path = Path(mask_path)
    if not path.exists():
        return None
    mask = Image.open(path).convert("L")
    if target_size is not None and mask.size != target_size:
        mask = mask.resize(target_size, Image.NEAREST)
    return np.array(mask) > 0


def _bbox_slice(bbox: list[float], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    width, height = image_size
    x1 = max(0, min(width - 1, int(round(bbox[0] * width))))
    y1 = max(0, min(height - 1, int(round(bbox[1] * height))))
    x2 = max(x1 + 1, min(width, int(round(bbox[2] * width))))
    y2 = max(y1 + 1, min(height, int(round(bbox[3] * height))))
    return x1, y1, x2, y2


class DepthAnything3Expert:
    expert_name = "depth"
    controller_kind = "depth"
    expert_aliases: tuple[str, ...] = ()
    _MODEL_CACHE: dict[tuple[str, str, str], Any] = {}
    _DEPTH_CACHE: dict[tuple[str, str, str, int, str], np.ndarray] = {}
    _CACHE_LOCK = threading.Lock()
    _INFERENCE_LOCKS: dict[tuple[str, str, str], threading.Lock] = {}
    _IMPORT_CACHE: dict[str, Any] = {}

    def __init__(
        self,
        *,
        repo_path: str,
        model_id: str,
        device: str = "cuda",
        nearer_is_smaller: bool = True,
        process_res: int = 504,
    ) -> None:
        self.repo_path = str(Path(repo_path).expanduser().resolve())
        self.model_id = str(model_id).strip()
        self.device = str(device).strip() or "cuda"
        self.nearer_is_smaller = bool(nearer_is_smaller)
        self.process_res = max(128, int(process_res))
        self._runtime_key = (self.repo_path, self.model_id, self.device)

    @classmethod
    def planner_card(cls) -> str:
        return (
            "Expert: `depth`\n"
            "Class: `DepthAnything3Expert`\n"
            "Role: run Depth Anything 3 and test a specified depth relation over already localized regions.\n"
            "Best for: in-front-of, behind, closer/farther, same-depth, and floating-like depth cues.\n"
            "Inputs: a structured `depth_query` plus localized regions.\n"
            "Output: a verdict with numeric depth statistics.\n"
            "Do not use for: viewpoint classification, OCR, semantic judgment, or inferring relation type from text."
        )

    def expert_spec(self) -> VisualExpertSpec:
        return VisualExpertSpec(
            expert_name=self.expert_name,
            class_name=self.__class__.__name__,
            controller_kind=self.controller_kind,
            planner_card=self.planner_card(),
            real_backend=True,
            aliases=self.expert_aliases,
        )

    @classmethod
    def is_configured(cls, *, repo_path: str, model_id: str) -> tuple[bool, str]:
        resolved_repo = Path(repo_path).expanduser().resolve()
        if not str(model_id).strip():
            return False, "Depth Anything 3 model_id is missing."
        if not resolved_repo.exists():
            return False, f"Depth Anything 3 repo path does not exist: {resolved_repo}"
        src_path = resolved_repo / "src"
        api_path = src_path / "depth_anything_3" / "api.py"
        if not api_path.exists():
            return False, f"Depth Anything 3 API was not found at: {api_path}"
        try:
            cls._load_da3_class(str(resolved_repo))
        except Exception as exc:
            return False, f"Depth Anything 3 import failed: {exc}"
        return True, ""

    def evaluate(
        self,
        *,
        image_path: str,
        depth_query: DepthQuery,
        candidate_regions: list[dict[str, Any]],
    ) -> ExpertOutcome:
        depth_map = self._estimate_depth_map(image_path)

        region_map = {
            str(region.get("region_id")): region
            for region in candidate_regions
            if str(region.get("region_id", "")).strip()
        }
        subject_regions = [region_map[region_id] for region_id in depth_query.subject_region_ids if region_id in region_map]
        object_regions = [region_map[region_id] for region_id in depth_query.object_region_ids if region_id in region_map]
        anchor_regions = [region_map[region_id] for region_id in depth_query.anchor_region_ids if region_id in region_map]

        subject_stats = self._region_depth_stats(depth_map, subject_regions)
        object_stats = self._region_depth_stats(depth_map, object_regions)
        anchor_stats = self._region_depth_stats(depth_map, anchor_regions)
        if subject_stats is None:
            return ExpertOutcome(
                status="ok",
                verdict="uncertain",
                confidence=0.2,
                summary="Depth requires localized subject regions.",
                backend=self._backend(),
            )
        tolerance = 0.06 if depth_query.tolerance is None else max(0.0, min(0.3, float(depth_query.tolerance)))

        verdict, confidence, summary, measurements = self._evaluate_query(
            query=depth_query,
            subject_stats=subject_stats,
            object_stats=object_stats,
            anchor_stats=anchor_stats,
            tolerance=tolerance,
        )
        return ExpertOutcome(
            status="ok",
            verdict=verdict,
            confidence=confidence,
            summary=summary,
            raw_output={
                "op": depth_query.op,
                "depth_measurements": measurements,
                "used_regions": [
                    {"region_id": region.get("region_id")}
                    for region in [*subject_regions, *object_regions, *anchor_regions]
                    if str(region.get("region_id", "")).strip()
                ],
                "mask_used": bool(
                    subject_stats.get("mask_used")
                    or (object_stats or {}).get("mask_used")
                    or (anchor_stats or {}).get("mask_used")
                ),
                "bbox_fallback_used": not bool(
                    subject_stats.get("mask_used")
                    or (object_stats or {}).get("mask_used")
                    or (anchor_stats or {}).get("mask_used")
                ),
            },
            backend=self._backend(),
        )

    @classmethod
    def _load_da3_class(cls, repo_path: str) -> Any:
        resolved_repo = str(Path(repo_path).expanduser().resolve())
        with cls._CACHE_LOCK:
            cached = cls._IMPORT_CACHE.get(resolved_repo)
            if cached is not None:
                return cached
        cls._prepare_da3_imports(resolved_repo)
        module = importlib.import_module("depth_anything_3.api")
        depth_anything_cls = getattr(module, "DepthAnything3", None)
        if depth_anything_cls is None:
            raise ImportError("DepthAnything3 class was not found in depth_anything_3.api")
        with cls._CACHE_LOCK:
            cls._IMPORT_CACHE[resolved_repo] = depth_anything_cls
        return depth_anything_cls

    @classmethod
    def _prepare_da3_imports(cls, repo_path: str) -> None:
        resolved_repo = Path(repo_path).expanduser().resolve()
        src_path = resolved_repo / "src"
        if not src_path.exists():
            raise FileNotFoundError(f"Depth Anything 3 src path does not exist: {src_path}")
        src_path_str = str(src_path)
        if src_path_str not in sys.path:
            sys.path.insert(0, src_path_str)
        cls._ensure_omegaconf_compat()
        cls._ensure_optional_stub("plyfile", {"PlyData": type("PlyData", (), {}), "PlyElement": type("PlyElement", (), {})})
        cls._ensure_optional_stub("trimesh")
        cls._ensure_optional_stub("open3d")
        cls._ensure_optional_stub("pycolmap")
        cls._ensure_evo_stub()

    @staticmethod
    def _ensure_optional_stub(module_name: str, attrs: dict[str, Any] | None = None) -> None:
        if module_name in sys.modules:
            return
        if importlib.util.find_spec(module_name) is not None:
            return
        module = types.ModuleType(module_name)
        for key, value in (attrs or {}).items():
            setattr(module, key, value)
        sys.modules[module_name] = module

    @staticmethod
    def _ensure_evo_stub() -> None:
        if "evo.core.trajectory" in sys.modules:
            return
        if importlib.util.find_spec("evo") is not None:
            return
        evo_module = types.ModuleType("evo")
        evo_core_module = types.ModuleType("evo.core")
        evo_trajectory_module = types.ModuleType("evo.core.trajectory")

        class PosePath3D:
            def __init__(self, poses_se3: Any = None) -> None:
                self.poses_se3 = [] if poses_se3 is None else poses_se3

            def align(self, other: Any, correct_scale: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
                del other, correct_scale
                raise RuntimeError("PosePath3D.align is unavailable in the AutoEval DA3 compatibility stub.")

        evo_trajectory_module.PosePath3D = PosePath3D
        sys.modules["evo"] = evo_module
        sys.modules["evo.core"] = evo_core_module
        sys.modules["evo.core.trajectory"] = evo_trajectory_module

    @staticmethod
    def _ensure_omegaconf_compat() -> None:
        from omegaconf import OmegaConf

        if not hasattr(OmegaConf, "to_object"):
            def _to_object(config: Any) -> Any:
                to_container = getattr(OmegaConf, "to_container", None)
                if to_container is None:
                    raise AttributeError("OmegaConf does not expose to_object or to_container.")
                return to_container(config, resolve=True)

            OmegaConf.to_object = staticmethod(_to_object)

        if hasattr(OmegaConf, "register_new_resolver"):
            return

        def _register_new_resolver(name: str, resolver: Any) -> None:
            has_resolver = getattr(OmegaConf, "has_resolver", None)
            if callable(has_resolver):
                try:
                    if has_resolver(name):
                        return
                except Exception:
                    pass
            register_resolver = getattr(OmegaConf, "register_resolver", None)
            if register_resolver is None:
                raise AttributeError("OmegaConf does not expose register_resolver or register_new_resolver.")
            try:
                register_resolver(name, resolver)
            except Exception:
                if callable(has_resolver) and has_resolver(name):
                    return
                raise

        OmegaConf.register_new_resolver = staticmethod(_register_new_resolver)

    def _estimate_depth_map(self, image_path: str) -> np.ndarray:
        cache_key = (self.repo_path, self.model_id, self.device, self.process_res, str(image_path))
        with self._CACHE_LOCK:
            cached = self._DEPTH_CACHE.get(cache_key)
            if cached is not None:
                return cached
        model = self._ensure_runtime()
        with self._inference_lock():
            prediction = model.inference(
                [str(image_path)],
                process_res=self.process_res,
                process_res_method="upper_bound_resize",
            )
            depth = getattr(prediction, "depth", None)
            if depth is None or len(depth) < 1:
                raise RuntimeError("Depth Anything 3 did not return a single-image depth map.")
            depth_map = np.asarray(depth[0], dtype=np.float32)
        depth_min = float(depth_map.min())
        depth_max = float(depth_map.max())
        if depth_max > depth_min:
            depth_map = (depth_map - depth_min) / (depth_max - depth_min)
        else:
            depth_map = np.zeros_like(depth_map)
        with self._CACHE_LOCK:
            self._DEPTH_CACHE[cache_key] = depth_map
        return depth_map

    def _ensure_runtime(self) -> Any:
        with self._CACHE_LOCK:
            runtime = self._MODEL_CACHE.get(self._runtime_key)
            if runtime is not None:
                return runtime
        depth_anything_cls = self._load_da3_class(self.repo_path)
        model = depth_anything_cls.from_pretrained(self.model_id)
        model = model.to(self.device)
        model.eval()
        with self._CACHE_LOCK:
            self._MODEL_CACHE[self._runtime_key] = model
            self._INFERENCE_LOCKS.setdefault(self._runtime_key, threading.Lock())
        return model

    def _inference_lock(self) -> threading.Lock:
        with self._CACHE_LOCK:
            return self._INFERENCE_LOCKS.setdefault(self._runtime_key, threading.Lock())

    def _region_depth_stats(self, depth_map: np.ndarray, regions: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not regions:
            return None
        values: list[np.ndarray] = []
        mask_used = False
        image_size = (depth_map.shape[1], depth_map.shape[0])
        for region in regions:
            mask_path = region.get("mask_path")
            if mask_path:
                mask = _binary_mask(mask_path, target_size=image_size)
                if mask is not None and np.any(mask):
                    values.append(depth_map[mask])
                    mask_used = True
                    continue
            bbox = normalize_bbox(region.get("bbox"))
            if bbox is None:
                continue
            x1, y1, x2, y2 = _bbox_slice(bbox, image_size)
            patch = depth_map[y1:y2, x1:x2]
            if patch.size > 0:
                values.append(patch.reshape(-1))
        if not values:
            return None
        stacked = np.concatenate(values)
        return {
            "mean": float(stacked.mean()),
            "median": float(np.median(stacked)),
            "std": float(stacked.std()),
            "mask_used": mask_used,
        }

    def _evaluate_query(
        self,
        *,
        query: DepthQuery,
        subject_stats: dict[str, Any],
        object_stats: dict[str, Any] | None,
        anchor_stats: dict[str, Any] | None,
        tolerance: float,
    ) -> tuple[str, float, str, dict[str, Any]]:
        subject_depth = float(subject_stats["median"])
        object_depth = float(object_stats["median"]) if object_stats is not None else None
        anchor_depth = float(anchor_stats["median"]) if anchor_stats is not None else None
        delta = None if object_depth is None else subject_depth - object_depth
        measurements = {
            "subject_median_depth": round(subject_depth, 4),
            "object_median_depth": round(object_depth, 4) if object_depth is not None else None,
            "anchor_median_depth": round(anchor_depth, 4) if anchor_depth is not None else None,
            "delta": round(delta, 4) if delta is not None else None,
            "tolerance": round(tolerance, 4),
            "nearer_is_smaller": self.nearer_is_smaller,
        }

        if query.op in {"in_front_of", "closer_than"}:
            if object_depth is None:
                return "uncertain", 0.25, "Depth comparison requires localized object regions.", measurements
            compare = (object_depth - subject_depth) if self.nearer_is_smaller else (subject_depth - object_depth)
            if compare >= tolerance:
                return "supported", 0.76, "Depth evidence supports the subject being closer.", measurements
            if compare <= -tolerance:
                return "contradicted", 0.74, "Depth evidence contradicts the subject being closer.", measurements
            return "uncertain", 0.42, "Depth gap is too small for a decisive nearer/farther judgment.", measurements

        if query.op in {"behind", "farther_than"}:
            if object_depth is None:
                return "uncertain", 0.25, "Depth comparison requires localized object regions.", measurements
            compare = (subject_depth - object_depth) if self.nearer_is_smaller else (object_depth - subject_depth)
            if compare >= tolerance:
                return "supported", 0.76, "Depth evidence supports the subject being farther.", measurements
            if compare <= -tolerance:
                return "contradicted", 0.74, "Depth evidence contradicts the subject being farther.", measurements
            return "uncertain", 0.42, "Depth gap is too small for a decisive nearer/farther judgment.", measurements

        if query.op == "same_depth":
            if object_depth is None:
                return "uncertain", 0.25, "Same-depth comparison requires localized object regions.", measurements
            if abs(delta or 0.0) <= tolerance:
                return "supported", 0.7, "The localized regions have similar estimated depth.", measurements
            if abs(delta or 0.0) >= tolerance * 2.0:
                return "contradicted", 0.68, "The localized regions have clearly different estimated depth.", measurements
            return "uncertain", 0.42, "Depth similarity is borderline.", measurements

        if query.op == "floating":
            if anchor_depth is None:
                return "uncertain", 0.22, "Floating requires an anchor/support region in the depth query.", measurements
            compare = abs(subject_depth - anchor_depth)
            if compare <= tolerance:
                return "supported", 0.58, "Depth is compatible with the subject floating near the anchor plane.", measurements
            if compare >= tolerance * 2.0:
                return "contradicted", 0.55, "Depth strongly differs from the anchor plane, which argues against simple floating.", measurements
            return "uncertain", 0.4, "Depth alone is too weak to decide floating here.", measurements

        return "uncertain", 0.2, f"Unsupported depth operation: {query.op}", measurements

    def _backend(self) -> dict[str, Any]:
        return {
            "backend_type": "expert:depth_anything_v3",
            "expert_name": self.expert_name,
            "fallback_used": False,
            "real_backend": True,
            "model_id": self.model_id,
            "repo_path": self.repo_path,
            "device": self.device,
            "process_res": self.process_res,
        }
