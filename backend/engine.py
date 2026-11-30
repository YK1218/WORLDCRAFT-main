"""Reconstruction engines: Depth Anything 3 on the GPU, or a mock for UI work."""
from __future__ import annotations

import logging
import importlib.util
import sys
import time
from dataclasses import dataclass
from types import ModuleType

import numpy as np
from PIL import Image

from . import config

log = logging.getLogger("worldcraft.engine")


def _install_da3_optional_export_shims():
    """DA3 imports optional video/COLMAP exporters with its inference API.

    WORLDCRAFT uses DA3 depth and poses, not those export formats. Keep CPU installs small
    by allowing the inference API to import when MoviePy or pycolmap aren't installed.
    """
    if importlib.util.find_spec("moviepy") is None:
        moviepy = ModuleType("moviepy")
        moviepy.__path__ = []
        editor = ModuleType("moviepy.editor")

        class _UnavailableVideoExporter:
            def __init__(self, *args, **kwargs):
                raise ImportError("MoviePy is only needed for DA3 Gaussian-splat video export")

        editor.ImageSequenceClip = _UnavailableVideoExporter
        moviepy.editor = editor
        sys.modules["moviepy"] = moviepy
        sys.modules["moviepy.editor"] = editor
    if importlib.util.find_spec("pycolmap") is None:
        sys.modules["pycolmap"] = ModuleType("pycolmap")


@dataclass
class Recon:
    depth: np.ndarray          # (N, H, W) z-depth
    conf: np.ndarray | None    # (N, H, W)
    sky: np.ndarray | None     # (N, H, W) bool
    extrinsics: np.ndarray     # (N, 3, 4) world-to-camera, OpenCV axes
    intrinsics: np.ndarray     # (N, 3, 3) at the processed resolution
    images: np.ndarray         # (N, H, W, 3) uint8, processed resolution
    metric: bool               # depth in meters?
    seconds: float


class DA3Engine:
    name = "da3"

    def __init__(self, model_id: str, scale_model_id: str | None = None):
        import torch
        _install_da3_optional_export_shims()
        from depth_anything_3.api import DepthAnything3

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info("Loading %s on %s …", model_id, self.device)
        self.model = DepthAnything3.from_pretrained(model_id).to(device=self.device)
        self.model.eval()
        self.model_id = model_id
        upper = model_id.upper()
        self.metric = "NESTED" in upper
        if "METRIC-LARGE" in upper or "MONO-LARGE" in upper:
            log.warning("%s is a single-view model: it cannot estimate camera poses for a room scan. "
                        "Use DA3NESTED-GIANT-LARGE-1.1 (metric) or DA3-LARGE-1.1 / DA3-BASE.", model_id)

        # Small GPUs: an any-view model for shape + DA3METRIC-LARGE for real-world scale.
        # This is what the Nested model does internally, with a lighter any-view half.
        self.scale_model = None
        if scale_model_id and not self.metric:
            log.info("Loading %s for metric scale …", scale_model_id)
            self.scale_model = DepthAnything3.from_pretrained(scale_model_id).to(device=self.device)
            self.scale_model.eval()
            self.metric = True
            self.model_id = f"{model_id} + {scale_model_id.split('/')[-1]}"

    @property
    def device_name(self) -> str:
        if self.device.type == "cuda":
            # AMD GPUs run through ROCm/HIP, which PyTorch exposes as "cuda".
            backend = "ROCm" if getattr(self.torch.version, "hip", None) else "CUDA"
            return f"{self.torch.cuda.get_device_name(self.device)} ({backend})"
        return "CPU"

    @property
    def vram_gb(self) -> float | None:
        if self.device.type != "cuda":
            return None
        return self.torch.cuda.get_device_properties(self.device).total_memory / 1024 ** 3

    def _infer(self, model, images, process_res):
        """Run the model; on GPU out-of-memory retry the same frames at a lower resolution.
        (Frames are never dropped: the streaming map needs every frame it asked for.)"""
        res = process_res
        while True:
            try:
                return model.inference(images, process_res=res), images, res
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                if res <= 224:
                    raise
                res = max(224, res - 84)
                log.warning("GPU out of memory with %d frames; retrying at %d px", len(images), res)
            finally:
                if self.device.type == "cuda":
                    self.torch.cuda.empty_cache()

    def run(self, images: list[Image.Image], process_res: int, view_ids=None, meta=None) -> Recon:
        """meta (phone sensor heading per frame) is only used by the mock engine."""
        t0 = time.time()
        pred, used, res = self._infer(self.model, images, process_res)
        ext = np.asarray(pred.extrinsics)
        if ext.shape[-2] == 4:
            ext = ext[:, :3, :]
        rec = Recon(
            depth=np.asarray(pred.depth, dtype=np.float32),
            conf=None if pred.conf is None else np.asarray(pred.conf, dtype=np.float32),
            sky=None if getattr(pred, "sky", None) is None else np.asarray(pred.sky).astype(bool),
            extrinsics=ext.astype(np.float64),
            intrinsics=np.asarray(pred.intrinsics, dtype=np.float64),
            images=np.asarray(pred.processed_images, dtype=np.uint8),
            metric=bool(getattr(pred, "is_metric", 0)) or ("NESTED" in self.model_id.upper()),
            seconds=0.0,
        )
        if self.scale_model is not None:
            scale = self._metric_scale(used, res, rec)
            if scale is not None:
                rec.depth *= np.float32(scale)
                rec.extrinsics[:, :, 3] *= scale  # same rotation, distances in meters
                rec.metric = True
        rec.seconds = time.time() - t0
        return rec

    def _metric_scale(self, images, process_res, rec: Recon, max_views: int = 6) -> float | None:
        """Least-squares-style scale between the any-view depth and DA3METRIC-LARGE (meters)."""
        n = len(images)
        idx = np.unique(np.linspace(0, n - 1, min(n, max_views)).round().astype(int))
        pred, _, _ = self._infer(self.scale_model, [images[i] for i in idx], process_res)
        raw = np.asarray(pred.depth, dtype=np.float32)
        sky = None if getattr(pred, "sky", None) is None else np.asarray(pred.sky).astype(bool)
        return metric_scale_factor(raw, sky, rec.depth[idx], None if rec.conf is None else rec.conf[idx],
                                   rec.intrinsics[idx])


def metric_scale_factor(raw_metric, sky, depth, conf, intrinsics) -> float | None:
    """DA3METRIC-LARGE gives depth_m = raw * focal_px / 300. Compare with the any-view depth
    on confident, non-sky pixels and return one robust scale (median of ratios)."""
    import cv2

    ratios = []
    for k in range(len(depth)):
        d = depth[k]
        m = raw_metric[k]
        if m.shape != d.shape:
            m = cv2.resize(m, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR)
        focal = 0.5 * (intrinsics[k][0, 0] + intrinsics[k][1, 1])
        m = m * (focal / 300.0)
        ok = np.isfinite(d) & np.isfinite(m) & (d > 0) & (m > 0)
        if conf is not None:
            ok &= conf[k] >= np.median(conf[k])
        if sky is not None:
            s = sky[k]
            if s.shape != d.shape:
                s = cv2.resize(s.astype(np.uint8), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            ok &= ~s
        if ok.sum() > 200:
            ratios.append(m[ok] / d[ok])
    if not ratios:
        log.warning("Metric scale: not enough confident pixels; keeping relative scale for this update")
        return None
    r = np.concatenate(ratios)
    scale = float(np.median(r))
    spread = float(np.percentile(r, 75) / max(np.percentile(r, 25), 1e-9))
    log.info("Metric scale %.4f (IQR ratio %.2f)", scale, spread)
    return scale if np.isfinite(scale) and scale > 0 else None


class MockEngine:
    """Renders a synthetic room instead of running a model. The input frames only set
    how many views there are. Lets you build and test everything without a GPU."""

    name = "mock"
    model_id = "mock-room"
    device_name = "none (synthetic room)"
    vram_gb = None
    metric = True

    # Degrees walked around the room per keyframe, so coverage grows as you "scan".
    DEG_PER_KEYFRAME = 15.0

    def run(self, images: list[Image.Image], process_res: int, view_ids=None, meta=None) -> Recon:
        from .mock_scene import render_cams, render_views, sweep_cams

        t0 = time.time()
        w = max(224, min(process_res, 504))
        h = int(round(w * 0.75))
        ids = list(range(len(images))) if view_ids is None else list(view_ids)
        if meta and all(m and m.get("yaw") is not None for m in meta):
            # Quick scan: the phone's sensor heading says where each frame was looking.
            spot = meta[0].get("spot") or "middle"
            eyes, targets = sweep_cams(spot, [m["yaw"] for m in meta], [m.get("pitch", -20.0) for m in meta])
            depth, conf, w2c, K, imgs = render_cams(eyes, targets, w, h, seed=sum(ids) + len(ids))
        else:
            angles = [min(330.0, i * self.DEG_PER_KEYFRAME) for i in ids]
            depth, conf, w2c, K, imgs = render_views(len(images), width=w, height=h, seed=len(images), angles_deg=angles)
        if ids and min(ids) > 0:
            # Like a real model, later chunks come back at their own arbitrary scale.
            k = 0.75 + 0.5 * ((min(ids) * 7919) % 101) / 100.0
            depth = depth * k
            w2c = w2c.copy()
            w2c[:, :, 3] *= k
        time.sleep(0.3)  # feel a bit like a model
        return Recon(depth=depth, conf=conf, sky=None, extrinsics=w2c.astype(np.float64),
                     intrinsics=K.astype(np.float64), images=imgs, metric=True, seconds=time.time() - t0)


def create_engine():
    choice = config.ENGINE
    if choice == "mock":
        return MockEngine()
    if choice == "auto":
        try:
            import torch
            import depth_anything_3  # noqa: F401
        except ImportError as exc:
            log.warning("Depth Anything 3 is not installed (%s). Using the mock engine.", exc)
            return MockEngine()
        if not torch.cuda.is_available():
            model_id = config.MODEL_ID if config.MODEL_SET else config.CPU_MODEL
            log.warning("No CUDA/ROCm device found. Running %s on CPU; capture previews are deferred until Build.",
                        model_id)
            return DA3Engine(model_id, config.SCALE_MODEL or None)

    model_id, scale_id = config.MODEL_ID, config.SCALE_MODEL or None
    try:
        import torch
        vram = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3 if torch.cuda.is_available() else None
    except Exception:
        vram = None
    if vram is not None and vram < 12 and not config.MODEL_SET:
        # The 1.4B Nested model doesn't fit in 8-10 GB. Same idea, lighter: DA3-LARGE + metric scale model.
        model_id = config.SMALL_GPU_MODEL
        scale_id = scale_id or config.SMALL_GPU_SCALE_MODEL
        log.info("%.0f GB GPU: using %s with %s for metric scale (set WORLDCRAFT_MODEL to override)",
                 vram, model_id, scale_id)
    return DA3Engine(model_id, scale_id)
