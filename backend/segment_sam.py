"""SAM (Segment Anything) on top of the 3D object boxes.

The geometry finds *where* things are; SAM decides *exactly which pixels* belong to each one.
For every object, its best photos (already chosen by objects.attach_views) are given to SAM with
the object's box as the prompt. Each mask is lifted back into 3D with that photo's depth:

  - points that the mask covers join the object (cleaner outline, nothing of the floor or wall),
  - points the photo clearly shows but the mask leaves out are taken away from it,
  - if those left-out points are a big piece of their own, they become a new object
    (two things that touched in 3D, e.g. a chair pushed under a table, are split apart).

Each object also gets a cut-out photo with a transparent background (objects/obj_NN_cut.png).

Models (transformers): facebook/sam-vit-base (default, ~0.4 GB), sam-vit-large, sam-vit-huge.
In the simulated room (no real photos) a colour-based stand-in plays SAM's part.
"""
from __future__ import annotations

import logging
import threading

import numpy as np
from PIL import Image

from . import config, objects as objmod

log = logging.getLogger("worldcraft.sam")

_LOCK = threading.Lock()
_CACHE: dict[str, object] = {}


class SamSegmenter:
    def __init__(self, model_id: str, device=None):
        import torch
        from transformers import SamModel, SamProcessor

        self.torch = torch
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.info("Loading %s on %s …", model_id, self.device)
        self.processor = SamProcessor.from_pretrained(model_id)
        self.model = SamModel.from_pretrained(model_id).to(self.device).eval()
        self.name = f"sam ({model_id.split('/')[-1]})"

    def masks(self, image: Image.Image, boxes: list[list[float]]):
        """One mask (bool, image size) and quality score per box."""
        torch = self.torch
        inputs = self.processor(image, input_boxes=[boxes], return_tensors="pt")
        with torch.no_grad():
            emb = self.model.get_image_embeddings(inputs["pixel_values"].to(self.device))
            out = self.model(image_embeddings=emb, input_boxes=inputs["input_boxes"].to(self.device),
                             multimask_output=False)
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu())[0]
        scores = out.iou_scores.cpu().numpy().reshape(-1)
        return [(masks[i, 0].numpy().astype(bool), float(scores[i])) for i in range(len(boxes))]


class ColorSegmenter:
    """Stand-in for the simulated room only: its objects are flat-coloured boxes, so "same colour
    as the middle of the box, connected to it" is the right mask there. Not used on real photos."""

    name = "sam stand-in (simulated room)"

    def masks(self, image: Image.Image, boxes):
        import cv2

        img = np.asarray(image.convert("RGB")).astype(np.int16)
        H, W = img.shape[:2]
        out = []
        for x0, y0, x1, y1 in boxes:
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
            m = np.zeros((H, W), bool)
            if x1 - x0 < 3 or y1 - y0 < 3:
                out.append((m, 0.0))
                continue
            crop = img[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            # like SAM with a box prompt: the biggest single-coloured thing filling the box
            # (hue only, so a box's lit top and shaded front count as one colour)
            s_px = np.maximum(crop.sum(axis=2, keepdims=True), 1.0)
            chroma = (crop / s_px)[..., :2]
            codes = np.round(chroma / 0.02).astype(int).reshape(-1, 2)
            vals, cnt = np.unique(codes, axis=0, return_counts=True)
            best, best_n = None, 0
            for code in vals[np.argsort(-cnt)[:4]]:
                ref = code * 0.02
                close = (np.abs(chroma - ref).max(axis=2) < 0.025).astype(np.uint8)
                n, lab = cv2.connectedComponents(close)
                if n < 2:
                    continue
                sizes = np.bincount(lab.ravel())[1:]
                k = int(np.argmax(sizes)) + 1
                if sizes[k - 1] > best_n:
                    best, best_n = lab == k, int(sizes[k - 1])
            c = best is not None and best_n > 0.05 * ch * cw
            if c:
                m[y0:y1, x0:x1] = best
            out.append((m, 0.9 if c else 0.0))
        return out


def load_segmenter(engine):
    """SAM if it can be loaded, the colour stand-in for the simulated room, else None (geometry only)."""
    mode = config.SAM
    if mode == "off":
        return None
    if engine is not None and engine.name == "mock" and mode in ("auto", "color"):
        return ColorSegmenter()
    key = config.SAM_MODEL
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        try:
            seg = SamSegmenter(config.SAM_MODEL, getattr(engine, "device", None))
        except Exception as exc:  # transformers missing, no download, out of memory …
            log.warning("SAM not available (%s). Objects are separated by geometry only. "
                        "Install it with: python -m pip install transformers", exc)
            seg = None
        _CACHE[key] = seg
        return seg


def refine(result: dict, frames: dict, T: np.ndarray, out_dir, segmenter, use_original: bool,
           gpu_lock=None, min_size_m: float = 0.08) -> dict:
    """Sharpen every object with SAM masks from its best views. Adds new objects for pieces that
    turn out to be separate things. Returns a small summary for scene.json."""
    import cv2

    objs = result["objects"]
    pts = result["_points"]
    u = result.get("_unit", 1.0)
    floor_cut = result.get("_floor_cut", 0.04 * u)
    walls = result.get("_walls", [])
    if not objs or segmenter is None:
        return {"method": "geometry only", "refined": 0, "split": 0}

    # every (object, view) pair, grouped per photo so each photo is encoded once
    jobs: dict[int, list[tuple[int, int]]] = {}
    for oi, o in enumerate(objs):
        for vi, v in enumerate((o.get("views") or [])[:3]):
            if v["kf"] in frames:
                jobs.setdefault(v["kf"], []).append((oi, vi))
    masks: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    for kf, pairs in jobs.items():
        f = frames[kf]
        img = Image.open(f.path).convert("RGB") if use_original else Image.fromarray(f.image)
        boxes = [objs[oi]["views"][vi]["bbox"] for oi, vi in pairs]
        try:
            if gpu_lock is not None:
                with gpu_lock:
                    res = segmenter.masks(img, boxes)
            else:
                res = segmenter.masks(img, boxes)
        except Exception:
            log.exception("SAM failed on frame %d", kf)
            continue
        for (oi, vi), r in zip(pairs, res):
            masks[(oi, vi)] = r

    out_dir.mkdir(parents=True, exist_ok=True)
    new_parts, refined = [], 0
    for oi, o in enumerate(objs):
        P, C = pts[oi]
        n_in = np.zeros(len(P), np.int16)
        n_out = np.zeros(len(P), np.int16)
        others = [(np.array(x["footprint"]).min(axis=0), np.array(x["footprint"]).max(axis=0), x["bottom"], x["top"])
                  for j, x in enumerate(objs) if j != oi]
        add_P, add_C, scores = [], [], []
        best_cut = None
        for vi, v in enumerate((o.get("views") or [])[:3]):
            mk = masks.get((oi, vi))
            if mk is None or mk[1] < 0.55 or mk[0].sum() < 30:
                continue
            m_full, score = mk
            f = frames[v["kf"]]
            H, W = f.depth.shape
            m = cv2.resize(m_full.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            inner = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
            loose = cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0
            M = T @ f.c2w
            Minv = np.linalg.inv(M)

            # 1) lift the mask into 3D
            ys, xs = np.nonzero(inner)
            d = f.depth[ys, xs]
            ok = (d > 0) & np.isfinite(d)
            if f.conf is not None:
                ok &= f.conf[ys, xs] >= f.conf_cut
            ys, xs, d = ys[ok], xs[ok], d[ok]
            if len(d):
                cam = (np.linalg.inv(f.K) @ np.stack([xs, ys, np.ones_like(xs)], 0).astype(np.float64)) * d[None]
                Q = (M[:3, :3] @ cam + M[:3, 3:4]).T
                lo = np.array(o["footprint"]).min(axis=0) - 0.25 * u
                hi = np.array(o["footprint"]).max(axis=0) + 0.25 * u
                keep = (Q[:, 1] > floor_cut) & (Q[:, 1] < o["top"] + 0.25 * u) & \
                       np.all((Q[:, [0, 2]] >= lo) & (Q[:, [0, 2]] <= hi), axis=1)
                for w in walls:
                    keep &= objmod._wall_dist(Q, w) < -w["margin"]
                for lo2, hi2, b2, t2 in others:   # don't take points that are inside another object's box
                    keep &= ~(np.all((Q[:, [0, 2]] >= lo2) & (Q[:, [0, 2]] <= hi2), axis=1)
                              & (Q[:, 1] >= b2 - 0.01 * u) & (Q[:, 1] <= t2 + 0.01 * u))
                add_P.append(Q[keep].astype(np.float32))
                add_C.append(f.image[ys[keep], xs[keep]])

            # 2) points this photo clearly shows outside the mask don't belong to the object
            pc = P @ Minv[:3, :3].T + Minv[:3, 3]
            z = pc[:, 2]
            front = z > 0.05 * u
            zz = np.maximum(z, 1e-6)
            uu = np.round(f.K[0, 0] * pc[:, 0] / zz + f.K[0, 2]).astype(int)
            vv = np.round(f.K[1, 1] * pc[:, 1] / zz + f.K[1, 2]).astype(int)
            ins = front & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            idx = np.flatnonzero(ins)
            dm = f.depth[vv[idx], uu[idx]]
            seen = (dm > 0) & (np.abs(z[idx] - dm) < 0.05 * dm + 0.03 * u)
            outside = ~loose[vv[idx], uu[idx]]
            n_out[idx[seen & outside]] += 1
            n_in[idx[seen & ~outside]] += 1
            scores.append(score)
            if best_cut is None:
                best_cut = (f, m_full, v)
        if not scores:
            o["segmentation"] = "geometry"
            continue

        # left out by more views than included it
        drop = n_out > n_in
        # a big left-out piece is its own object (unless it sits inside another object's box)
        if drop.sum() >= max(150, 0.12 * len(P)):
            piece = _largest_piece(P[drop], 0.03 * u)
            if piece is not None:
                sel = np.flatnonzero(drop)[piece]
                Pn, Cn = P[sel], C[sel]
                ext = Pn.max(axis=0) - Pn.min(axis=0)
                inside_other = max((float(np.mean(np.all((Pn[:, [0, 2]] >= lo2) & (Pn[:, [0, 2]] <= hi2), axis=1)
                                                  & (Pn[:, 1] >= b2 - 0.02 * u) & (Pn[:, 1] <= t2 + 0.02 * u)))
                                    for lo2, hi2, b2, t2 in others), default=0.0)
                rest = P[~np.isin(np.arange(len(P)), sel)]
                under = False
                if len(rest) > 50:   # legs / a pedestal under the object's own top stay part of it
                    rlo, rhi = rest[:, [0, 2]].min(axis=0), rest[:, [0, 2]].max(axis=0)
                    cxz = Pn[:, [0, 2]].mean(axis=0)
                    under = bool(Pn[:, 1].max() < np.percentile(rest[:, 1], 99) - 0.05 * u
                                 and np.all((cxz >= rlo) & (cxz <= rhi)))
                if ext.max() >= min_size_m * u and len(Pn) >= 150 and inside_other < 0.5 and not under:
                    new_parts.append((Pn, Cn))
                    # everything of the original inside the new piece's box goes with it
                    lo_n, hi_n = Pn.min(axis=0) - 0.01 * u, Pn.max(axis=0) + 0.01 * u
                    drop |= np.all((P >= lo_n) & (P <= hi_n), axis=1)
                else:
                    drop[:] = False   # not a separate thing: keep it, the mask was just too tight
        Pk, Ck = P[~drop], C[~drop]
        if add_P:
            Pk = np.concatenate([Pk] + add_P)
            Ck = np.concatenate([Ck] + add_C)
        Pk, Ck = _voxel(Pk, Ck, 0.01 * u)
        if len(Pk) >= 40:
            pts[oi] = (Pk, Ck)
            objmod.refit_box(o, Pk, u)
        o["segmentation"] = "sam"
        o["sam_score"] = round(float(np.mean(scores)), 3)
        refined += 1
        if best_cut is not None:
            o["cutout"] = _cutout(best_cut, o["id"], out_dir, use_original)

    # new objects from split pieces
    split = 0
    n = len(objs)
    for Pn, Cn in new_parts:
        n += 1
        ext = Pn.max(axis=0) - Pn.min(axis=0)
        hint = "small item" if ext.max() < 0.45 * u else "object"
        o = {"id": f"obj_{n:02d}", "label": None, "label_source": None, "shape_hint": f"{hint} (split off by SAM)",
             "bottom": 0.0 if Pn[:, 1].min() < floor_cut + 0.06 * u else round(float(np.percentile(Pn[:, 1], 1)), 3),
             "color": "#{:02x}{:02x}{:02x}".format(*[int(c) for c in np.median(Cn, axis=0)]),
             "provenance": "observed", "inferred": [], "segmentation": "sam split", "points": int(len(Pn))}
        o["top"] = o["bottom"]
        objmod.refit_box(o, Pn, u)
        objs.append(o)
        pts.append((Pn, Cn))
        split += 1
    if split:
        # photos for the new ones
        sub = {"objects": objs[-split:], "_samples": [p[np.random.default_rng(0).choice(len(p), min(len(p), 300), replace=False)]
                                                       for p, _ in pts[-split:]]}
        objmod.attach_views(sub, list(frames.values()), T, out_dir, u, use_original=use_original, keep_existing=True)
    log.info("SAM (%s): %d objects refined, %d split off", segmenter.name, refined, split)
    return {"method": segmenter.name, "refined": refined, "split": split}


def _largest_piece(P, cell):
    from scipy import ndimage

    q = np.floor((P - P.min(axis=0)) / cell).astype(int)
    grid = np.zeros(q.max(axis=0) + 1, bool)
    grid[tuple(q.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return None
    pl = lab[tuple(q.T)]
    vals, cnt = np.unique(pl[pl > 0], return_counts=True)
    return np.flatnonzero(pl == vals[np.argmax(cnt)])


def _voxel(P, C, v):
    if len(P) == 0:
        return P, C
    q = np.floor((P - P.min(axis=0)) / v).astype(np.int64)
    key = (q[:, 0] * (q[:, 1].max() + 1) + q[:, 1]) * (q[:, 2].max() + 1) + q[:, 2]
    _, first = np.unique(key, return_index=True)
    return P[first], C[first]


def _cutout(best, oid, out_dir, use_original):
    """The object on a transparent background, cropped to its mask."""
    f, mask, v = best
    img = Image.open(f.path).convert("RGB") if use_original else Image.fromarray(f.image)
    if mask.shape != (img.height, img.width):
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 0
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    pad = 6
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(img.width, xs.max() + pad + 1), min(img.height, ys.max() + pad + 1)
    rgba = np.dstack([np.asarray(img), (mask * 255).astype(np.uint8)])[y0:y1, x0:x1]
    out = Image.fromarray(rgba, "RGBA")
    scale = min(448 / max(out.size), max(1.0, 192 / max(out.size)))
    if scale != 1.0:
        out = out.resize((max(1, int(out.width * scale)), max(1, int(out.height * scale))), Image.BICUBIC)
    name = f"{oid}_cut.png"
    out.save(out_dir / name)
    return f"objects/{name}"
