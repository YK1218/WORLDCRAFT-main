"""Mask out what ruins a room scan, in every photo, before the model is built.

From the lab photos: people (sitting or walking) get fused into the chairs, and windows and glass
partitions — dark at night — act as mirrors, so the model sees a second room behind them. Neither
can be fixed afterwards, but both are easy to *recognise* in a photo.

CLIPSeg (a small text-prompted segmentation model, ~0.6 GB, via transformers) is asked for each
prompt ("person", "window", …) in every keyframe. Where it is confident, that photo's depth is set
to "no data", so it never reaches the mesh, the objects or the shapes. Walls and floor behind a
person are still filled in from the other photos.

Prompts and threshold are settings (WORLDCRAFT_MASK_PROMPTS / WORLDCRAFT_MASK_THRESHOLD), so the
same code adapts to other rooms: add "television", "curtain", "monitor screen", … as needed.
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np
from PIL import Image

from . import config

log = logging.getLogger("worldcraft.mask")
_LOCK = threading.Lock()
_CACHE: dict[str, object] = {}


class ClipSegMasker:
    def __init__(self, model_id: str, device=None):
        import torch
        from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

        self.torch = torch
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info("Loading %s on %s …", model_id, self.device)
        self.processor = CLIPSegProcessor.from_pretrained(model_id)
        self.model = CLIPSegForImageSegmentation.from_pretrained(model_id).to(self.device).eval()
        self.name = f"clipseg ({model_id.split('/')[-1]})"

    def probabilities(self, image: Image.Image, prompts: list[str]) -> np.ndarray:
        """(len(prompts), H, W) probability per prompt, at the image's size."""
        torch = self.torch
        inputs = self.processor(text=prompts, images=[image] * len(prompts), padding="max_length",
                                return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        p = torch.sigmoid(logits).reshape(len(prompts), *logits.shape[-2:]).cpu().numpy()
        import cv2
        return np.stack([cv2.resize(x, image.size, interpolation=cv2.INTER_LINEAR) for x in p])


def load_masker(engine):
    if config.MASK == "off" or (engine is not None and engine.name == "mock" and config.MASK == "auto"):
        return None          # the simulated room has no people or glass
    key = config.MASK_MODEL
    with _LOCK:
        if key not in _CACHE:
            try:
                _CACHE[key] = ClipSegMasker(key, getattr(engine, "device", None))
            except Exception as exc:
                log.warning("People/glass masking not available (%s). Install with: python -m pip install transformers",
                            exc)
                _CACHE[key] = None
        return _CACHE[key]


def mask_frames(frames: list, masker, use_original: bool, gpu_lock=None) -> dict:
    """Set depth to 0 where a prompt is found, in every frame. Returns per-prompt pixel shares."""
    import cv2

    if masker is None or not frames:
        return {}
    t0 = time.time()
    prompts = config.MASK_PROMPTS
    share = {p: 0.0 for p in prompts}
    masked = 0
    for f in frames:
        img = Image.open(f.path).convert("RGB") if use_original else Image.fromarray(f.image)
        img.thumbnail((640, 640))
        try:
            if gpu_lock is not None:
                with gpu_lock:
                    prob = masker.probabilities(img, prompts)
            else:
                prob = masker.probabilities(img, prompts)
        except Exception:
            log.exception("Masking failed on %s", f.path.name)
            continue
        H, W = f.depth.shape
        hit = np.zeros((H, W), bool)
        for k, p in enumerate(prompts):
            m = cv2.resize(prob[k], (W, H), interpolation=cv2.INTER_LINEAR) > config.MASK_THRESHOLD
            share[p] += float(m.mean())
            hit |= m
        hit = cv2.dilate(hit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # include the outline
        d = f.depth.copy()
        d[hit] = 0
        f.depth = d
        f.room_pts = None
        masked += int(hit.sum())
    n = len(frames)
    info = {"model": masker.name, "prompts": prompts, "threshold": config.MASK_THRESHOLD,
            "share_percent": {p: round(100 * v / n, 1) for p, v in share.items()},
            "seconds": round(time.time() - t0, 1)}
    log.info("Masked %s in %.1fs", ", ".join(f"{p} {v}%" for p, v in info["share_percent"].items()), info["seconds"])
    return info
