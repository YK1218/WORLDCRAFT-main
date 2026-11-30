"""Furniture from a product photo or screenshot: cut the product out, turn its outline into a
polygon, build a 3D model from it at real size, and put it somewhere it fits in the room.

  1. Cut-out       transparent PNG → its alpha; plain studio background (most product pages) →
                   colour keying; otherwise SAM with a box prompt (when SAM is loaded), else GrabCut.
  2. Outline       the largest outer contour, simplified to a polygon (stored in scene.json).
  3. Shape         the cut-out becomes a solid: the front surface from Depth Anything 3's depth of the
                   photo when the DA3 engine is running (chair legs and armrests come out at different
                   depths), else a flat front with rounded edges. The back mirrors the front; the sides
                   follow the outline. One photo shows one side only: the back and sides are a guess and
                   are listed as inferred.
  4. Size          W × D × H from what you type (the product page's dimensions), else from a vision
                   model if one is set up (WORLDCRAFT_LLM), else typical sizes for that kind of furniture.
                   The photo's proportions fill in whatever is missing (W/H from the outline).
  5. Placing       the same placement rules as dragging: inside the walls, on the floor (small things
                   may go on a table top), not bumping into anything. Back against a wall and facing
                   the room when possible, keeping door openings clear.

The new object is an ordinary scene object: drag it, turn it, recolour it, undo it.
"""
from __future__ import annotations

import copy
import io
import logging
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import config, objects as objmod, scene_edit

log = logging.getLogger("worldcraft.product")

# kind: (height m, depth m or None, depth as a share of width when depth is None, form, words)
KINDS = {
    "chair":        (0.88, 0.55, None, "seat", ("chair", "dining chair", "office chair", "seat")),
    "armchair":     (0.85, 0.80, None, "seat", ("armchair", "accent chair", "recliner", "lounge chair")),
    "sofa":         (0.85, 0.88, None, "seat", ("sofa", "couch", "settee", "loveseat", "divan")),
    "bed":          (0.95, 2.00, None, "box", ("bed", "cot", "bunk")),
    "table":        (0.75, None, 0.60, "table", ("table", "dining table")),
    "coffee table": (0.45, None, 0.55, "table", ("coffee table", "centre table", "center table", "tea table")),
    "side table":   (0.55, None, 1.00, "table", ("side table", "end table", "bedside table", "nightstand")),
    "desk":         (0.75, 0.60, None, "table", ("desk", "study table", "writing table", "computer table", "workstation")),
    "wardrobe":     (1.95, 0.58, None, "box", ("wardrobe", "almirah", "cupboard", "closet", "armoire")),
    "bookshelf":    (1.80, 0.32, None, "box", ("bookshelf", "bookcase", "shelf", "shelving", "rack")),
    "cabinet":      (0.85, 0.45, None, "box", ("cabinet", "sideboard", "dresser", "chest of drawers", "drawers", "chest")),
    "tv unit":      (0.50, 0.40, None, "box", ("tv unit", "tv stand", "tv cabinet", "media unit", "entertainment unit")),
    "lamp":         (1.50, None, 1.00, "box", ("lamp", "floor lamp", "light")),
    "plant":        (1.00, None, 1.00, "box", ("plant", "planter", "pot")),
    "stool":        (0.45, None, 1.00, "box", ("stool", "pouf", "ottoman", "footstool")),
    "mirror":       (1.50, 0.04, None, "box", ("mirror",)),
    "other":        (0.80, None, 0.60, "box", ()),
}


class PlaceError(ValueError):
    """The product can't go anywhere in this room (message says why)."""


def kind_from_text(text: str | None) -> str | None:
    t = f" {(text or '').lower()} "
    best, n = None, 0
    for k, (*_, words) in KINDS.items():
        for w in words:
            if f" {w} " in t or f" {w}s " in t:
                if len(w) > n:
                    best, n = k, len(w)
    return best


# ------------------------------------------------------------------ 1. cut-out

def cut_out(img: Image.Image, segmenter=None, gpu_lock=None):
    """(rgb uint8 HxWx3, mask bool HxW, how)."""
    import cv2

    has_alpha = img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info)
    rgba = np.asarray(img.convert("RGBA"))
    rgb = rgba[..., :3].copy()
    H, W = rgb.shape[:2]
    mask, how = None, None
    if has_alpha and (rgba[..., 3] < 128).mean() > 0.03:
        mask, how = rgba[..., 3] >= 128, "transparent background"
    rough = None
    if mask is None:
        b = max(3, int(0.015 * min(H, W)))
        border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3),
                                 rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)]).astype(float)
        med = np.median(border, axis=0)
        bd = np.linalg.norm(border - med, axis=1)
        if np.percentile(bd, 90) < 26:                       # a plain studio / page background
            dist = np.linalg.norm(rgb.astype(float) - med, axis=2)
            rough = dist > max(28.0, 2.5 * float(np.percentile(bd, 90)))
            rough = _clean(rough)
            if 0.03 < rough.mean() < 0.97:
                mask, how = rough, "plain background removed"
    if segmenter is not None and type(segmenter).__name__ == "SamSegmenter":
        # SAM is better than colour keying when the product has background-coloured parts
        if rough is not None and rough.any():
            ys, xs = np.nonzero(rough)
            pad = 0.02 * max(H, W)
            box = [max(0, xs.min() - pad), max(0, ys.min() - pad), min(W - 1, xs.max() + pad), min(H - 1, ys.max() + pad)]
        else:
            box = [0.03 * W, 0.03 * H, 0.97 * W, 0.97 * H]
        try:
            if gpu_lock is not None:
                with gpu_lock:
                    (m, score), = segmenter.masks(Image.fromarray(rgb), [box])
            else:
                (m, score), = segmenter.masks(Image.fromarray(rgb), [box])
            m = _clean(m)
            if score >= 0.7 and 0.03 < m.mean() < 0.97 and (how != "transparent background"):
                mask, how = m, "SAM"
        except Exception:
            log.exception("SAM on the product photo failed; using the simpler cut-out")
    if mask is None:
        mask, how = _grabcut(rgb), "GrabCut"
    mask = _clean(mask)
    if mask.sum() < 0.01 * H * W:
        raise PlaceError("Couldn't find the product in that picture. Crop it so the product fills most of it.")
    return rgb, mask, how


def _grabcut(rgb):
    import cv2

    H, W = rgb.shape[:2]
    s = min(1.0, 512.0 / max(H, W))
    small = cv2.resize(rgb, (max(1, int(W * s)), max(1, int(H * s))), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    m = np.zeros((h, w), np.uint8)
    rect = (int(0.04 * w), int(0.04 * h), int(0.92 * w), int(0.92 * h))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), m, rect, bgd, fgd, 6, cv2.GC_INIT_WITH_RECT)
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    return cv2.resize(fg, (W, H), interpolation=cv2.INTER_NEAREST) > 0


def _clean(mask):
    """Drop specks, keep the product's pieces, fill pin-holes (keep real gaps, e.g. between legs)."""
    import cv2

    m = mask.astype(np.uint8)
    k = max(3, int(0.006 * max(m.shape)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m > 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= 0.04 * areas.max()) + 1
    m = np.isin(lab, keep).astype(np.uint8)
    inv = 1 - m
    n2, lab2, stats2, _ = cv2.connectedComponentsWithStats(inv, 4)
    H, W = m.shape
    for i in range(1, n2):
        x, y, w, h, a = stats2[i]
        touches = x == 0 or y == 0 or x + w == W or y + h == H
        if not touches and a < 0.004 * m.sum():
            m[lab2 == i] = 1
    return m > 0


# ------------------------------------------------------------------ 2. outline

def outline(mask, w_m, h_m, max_pts=64):
    """The silhouette as a polygon in metres on the product's front plane (x right, y up, origin at
    the bottom middle)."""
    import cv2

    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return []
    c = max(cs, key=cv2.contourArea)
    eps = 0.004 * cv2.arcLength(c, True)
    poly = cv2.approxPolyDP(c, eps, True)[:, 0, :]
    while len(poly) > max_pts:
        eps *= 1.4
        poly = cv2.approxPolyDP(c, eps, True)[:, 0, :]
    H, W = mask.shape
    return [[round((x / W - 0.5) * w_m, 3), round((1 - y / H) * h_m, 3)] for x, y in poly]


# ------------------------------------------------------------------ 3. shape

def relief_from_depth(rgb, mask, engine, gpu_lock):
    """0..1 per pixel (1 = nearest), from Depth Anything 3 on the photo; None if not available."""
    import cv2

    if engine is None or getattr(engine, "name", "") != "da3":
        return None
    try:
        with gpu_lock:
            rec = engine.run([Image.fromarray(rgb)], process_res=504)
        d = cv2.resize(np.asarray(rec.depth[0], np.float32), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        v = d[mask & np.isfinite(d) & (d > 0)]
        if len(v) < 100:
            return None
        near, far = np.percentile(v, 3), np.percentile(v, 97)
        if far - near < 1e-6:
            return None
        r = np.clip((far - d) / (far - near), 0, 1)
        return cv2.medianBlur((r * 255).astype(np.uint8), 5).astype(np.float32) / 255.0
    except Exception:
        log.exception("Depth Anything 3 on the product photo failed; using a flat front")
        return None


def build_mesh(rgb, mask, w_m, h_m, d_m, relief=None, form="box", cells=120):
    """A solid from the cut-out. Local frame: x = width (right), y = height (up, 0 = floor),
    z = depth (+z = the side the photo shows).

      body   front surface (Depth Anything 3's depth when given, else flat with rounded edges), back
             flat; sides follow the smoothed outline
      legs   thin rows under the body (≥ 2 separate legs) become a front pair and a back pair, not a plate
      seats  above seat height, the tall middle (the backrest) sits at the back as a thinner panel;
             the seat and the arms keep the full depth
    """
    import cv2
    import trimesh

    H, W = mask.shape
    if W >= H:
        nc, nr = cells, max(4, int(round(cells * H / W)))
    else:
        nr, nc = cells, max(4, int(round(cells * W / H)))
    m = mask.astype(np.float32)
    inside = cv2.resize(m, (nc + 1, nr + 1), interpolation=cv2.INTER_AREA) > 0.5
    wsum = cv2.resize(m, (nc + 1, nr + 1), interpolation=cv2.INTER_AREA)[..., None]
    col = cv2.resize(rgb.astype(np.float32) * m[..., None], (nc + 1, nr + 1), interpolation=cv2.INTER_AREA)
    col = np.where(wsum > 1e-3, col / np.maximum(wsum, 1e-3), np.median(rgb[mask], axis=0))
    jj, ii = np.meshgrid(np.arange(nc + 1), np.arange(nr + 1))
    X = (jj / nc - 0.5) * w_m
    Y = (1 - ii / nr) * h_m
    dt = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 3)
    bevel = np.clip(dt / max(2.0, 0.05 * min(nr, nc)), 0, 1)
    if relief is not None:
        rr = cv2.resize(relief, (nc + 1, nr + 1), interpolation=cv2.INTER_AREA)
        ZF = d_m / 2 - (1 - np.minimum(rr, 0.35 + 0.65 * bevel)) * d_m * 0.6
        ZB = -d_m / 2 + (1 - bevel) * d_m * 0.12
    else:
        ZF = d_m / 2 - (1 - bevel) * d_m * 0.22
        ZB = -ZF

    # legs: rows near the bottom that are mostly empty, with two or more separate pieces
    cover = mask.mean(axis=1)
    cut = None
    r = H - 1
    while r > 0 and cover[r] < 0.4:
        r -= 1
    leg_frac = (H - 1 - r) / H
    if 0.05 < leg_frac < 0.6 and form in ("seat", "table", "box"):
        row = mask[int((r + H) / 2)]
        runs = int(np.count_nonzero(np.diff(np.concatenate([[0], row.astype(np.int8), [0]])) == 1))
        if runs >= 2:
            cut = int(round(r / H * nr))
    # seats: the backrest stands at the back
    if form == "seat" and relief is None:
        body_rows = slice(0, cut + 1) if cut else slice(None)
        ys = float(np.clip(0.45 / max(h_m, 0.1), 0.35, 0.65)) * h_m
        top = np.where(inside[body_rows].any(axis=0), Y[body_rows].max(axis=0, initial=0, where=inside[body_rows]), 0)
        back_cols = top > ys + 0.6 * (h_m - ys)
        tb = max(0.10, 0.22 * d_m)
        rec = back_cols[None, :] & (Y > ys + 0.03 * h_m)
        ZF = np.where(rec, -d_m / 2 + tb * (0.6 + 0.4 * bevel), ZF)
        ZB = np.where(rec, -d_m / 2 + tb * 0.1 * (1 - bevel), ZB)

    parts = []
    if cut:
        upper = inside & (ii <= cut)
        lower = inside & (ii >= cut)
        parts.append((upper, ZF, ZB))
        t = min(0.06, 0.18 * d_m)
        parts.append((lower, np.full_like(ZF, d_m / 2), np.full_like(ZF, d_m / 2 - t)))
        parts.append((lower, np.full_like(ZF, -d_m / 2 + t), np.full_like(ZF, -d_m / 2)))
    else:
        parts.append((inside, ZF, ZB))
    meshes = [mm for mm in (_slab(v, X, Y, zf, zb, col) for v, zf, zb in parts) if mm is not None]
    if not meshes:
        raise PlaceError("The cut-out is too thin to build a model from.")
    mesh = trimesh.util.concatenate(meshes)
    light = np.array([0.35, 1.0, 0.55]) / np.linalg.norm([0.35, 1.0, 0.55])
    C = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(float)
    shadef = 0.78 + 0.22 * np.clip(mesh.vertex_normals @ light, 0, 1)
    C = np.clip(C * shadef[:, None], 0, 255)
    mesh.visual.vertex_colors = np.column_stack([C, np.full(len(C), 255)]).astype(np.uint8)
    return mesh


ROUND_KINDS = ("lamp", "plant", "stool")


def build_lathe(rgb, mask, w_m, h_m, rows=160, segs=48):
    """Round things (lamps, plants, pots, round stools): the outline turned around its middle. Each
    height gets the radius of the outline there and the photo's colours across it (front half; the
    back half repeats them)."""
    import cv2
    import trimesh

    H, W = mask.shape
    ys = np.linspace(0, H - 1, rows + 1).astype(int)
    cx = W / 2.0
    radius = np.zeros(rows + 1)
    for k, y in enumerate(ys):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            radius[k] = max(abs(xs.min() - cx), abs(xs.max() + 1 - cx))
    radius = cv2.GaussianBlur(radius.reshape(-1, 1).astype(np.float32), (1, 5), 0).ravel()
    s = w_m / W
    th = np.linspace(0, 2 * np.pi, segs + 1)
    R = radius[:, None] * s
    Yv = np.repeat(((1 - ys / (H - 1)) * h_m)[:, None], segs + 1, 1)
    V = np.stack([R * np.sin(th)[None], Yv, R * np.cos(th)[None]], -1).reshape(-1, 3)
    px = np.clip((cx + np.sin(th)[None] * radius[:, None]), 0, W - 1).astype(int)
    blurred = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), 1.5)
    med = np.median(rgb[mask], axis=0)
    C = np.where(mask[ys[:, None], px][..., None], blurred[ys[:, None], px], med).reshape(-1, 3)
    back = np.cos(th)[None].repeat(rows + 1, 0).reshape(-1) < 0
    C[back] *= 0.88
    idx = np.arange((rows + 1) * (segs + 1)).reshape(rows + 1, segs + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    F = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    # caps: top and bottom discs
    top_c, bot_c = len(V), len(V) + 1
    V = np.vstack([V, [0, h_m, 0], [0, 0, 0]])
    C = np.vstack([C, C[idx[0]].mean(0), C[idx[-1]].mean(0)])
    F = np.vstack([F, np.column_stack([np.full(segs, top_c), idx[0, 1:], idx[0, :-1]]),
                   np.column_stack([np.full(segs, bot_c), idx[-1, :-1], idx[-1, 1:]])])
    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
    mesh.fix_normals()
    light = np.array([0.35, 1.0, 0.55]) / np.linalg.norm([0.35, 1.0, 0.55])
    C = np.clip(C * (0.78 + 0.22 * np.clip(mesh.vertex_normals @ light, 0, 1))[:, None], 0, 255)
    mesh.visual.vertex_colors = np.column_stack([C, np.full(len(C), 255)]).astype(np.uint8)
    return mesh


def _slab(vin, X, Y, ZF, ZB, col, smooth=8):
    """Front and back height fields over the cells inside `vin`, joined by side walls along the
    outline (shared vertices, outline smoothed so the grid's staircase doesn't show)."""
    import cv2
    import trimesh

    nr, nc = vin.shape[0] - 1, vin.shape[1] - 1
    q = vin[:-1, :-1] & vin[:-1, 1:] & vin[1:, :-1] & vin[1:, 1:]
    if q.sum() < 2:
        return None
    used = np.zeros_like(vin)
    qi, qj = np.nonzero(q)
    for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
        used[qi + di, qj + dj] = True
    idx = -np.ones(vin.shape, int)
    idx[used] = np.arange(int(used.sum()))
    nv = int(used.sum())
    front = np.column_stack([X[used], Y[used], ZF[used]])
    back = np.column_stack([X[used], Y[used], ZB[used]])
    a, b, c, d = idx[qi, qj], idx[qi, qj + 1], idx[qi + 1, qj + 1], idx[qi + 1, qj]
    F_front = np.concatenate([np.stack([a, d, c], 1), np.stack([a, c, b], 1)])
    F_back = np.concatenate([np.stack([a, c, d], 1), np.stack([a, b, c], 1)]) + nv
    edges = np.concatenate([np.stack([a, b], 1), np.stack([b, c], 1), np.stack([c, d], 1), np.stack([d, a], 1)])
    key = set(map(tuple, edges.tolist()))
    bnd = np.array([(e1, e0) not in key for e0, e1 in edges.tolist()])
    E = edges[bnd]
    # smooth the outline in x/y (front and back together)
    if len(E) and smooth:
        nxt = np.full(nv, -1)
        prv = np.full(nv, -1)
        nxt[E[:, 0]] = E[:, 1]
        prv[E[:, 1]] = E[:, 0]
        ok = (nxt >= 0) & (prv >= 0)
        vv = np.flatnonzero(ok)
        xy = front[:, :2].copy()
        for _ in range(smooth):
            xy[vv] = 0.5 * xy[vv] + 0.25 * (xy[nxt[vv]] + xy[prv[vv]])
        front[:, :2] = xy
        back[:, :2] = xy
    V = np.concatenate([front, back])
    e0, e1 = E[:, 0], E[:, 1]
    t1 = np.stack([e0, e1, e1 + nv], 1)
    t2 = np.stack([e0, e1 + nv, e0 + nv], 1)
    # outward = away from the quad the edge belongs to
    qc = np.tile(np.column_stack([(X[qi, qj] + X[qi + 1, qj + 1]) / 2, (Y[qi, qj] + Y[qi + 1, qj + 1]) / 2]), (4, 1))[bnd]
    mid = (V[e0, :2] + V[e1, :2]) / 2
    nrm = np.cross(V[e1] - V[e0], V[e0 + nv] - V[e0])
    flip = (nrm[:, 0] * (mid - qc)[:, 0] + nrm[:, 1] * (mid - qc)[:, 1]) < 0
    t1[flip] = t1[flip][:, [0, 2, 1]]
    t2[flip] = t2[flip][:, [0, 2, 1]]
    F = np.concatenate([F_front, F_back, t1, t2])
    fc = col[used]
    blur = cv2.GaussianBlur(col.astype(np.float32), (0, 0), 3)[used]
    bc = (0.55 * blur + 0.45 * np.median(fc, axis=0)) * 0.85
    C = np.concatenate([fc, bc])
    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
    mesh.visual.vertex_colors = np.column_stack([np.clip(C, 0, 255), np.full(len(C), 255)]).astype(np.uint8)
    return mesh


# ------------------------------------------------------------------ 4. size

def resolve_size(aspect, kind, dims_cm, guess=None, ceiling=None):
    """(W, D, H) metres and where each number came from. aspect = width / height of the outline."""
    w, d, h = [(v / 100.0 if v else None) for v in dims_cm]
    src = {"w": "you" if w else None, "d": "you" if d else None, "h": "you" if h else None}
    g = guess or {}
    for k, key in (("w", "width_m"), ("d", "depth_m"), ("h", "height_m")):
        if src[k] is None and g.get(key):
            src[k] = "vision model"
            if k == "w":
                w = float(g[key])
            elif k == "d":
                d = float(g[key])
            else:
                h = float(g[key])
    kh, kd, kr, *_ = KINDS.get(kind, KINDS["other"])
    if h is None and w is not None:
        h, src["h"] = w / aspect, "photo proportions"
    if h is None:
        h, src["h"] = kh, f"typical {kind}"
    if w is None:
        w, src["w"] = h * aspect, "photo proportions"
    if d is None:
        d = kd if kd is not None else max(0.15, kr * w)
        if kind in ("lamp", "plant", "stool", "side table"):
            d = min(d, w)
        src["d"] = f"typical {kind}"
    if ceiling and h > ceiling - 0.02:
        if src["h"] == "you":
            raise PlaceError(f"It's {h:.2f} m tall; the ceiling is at {ceiling:.2f} m.")
        f = (ceiling - 0.05) / h
        w, h = w * f, h * f
    return (round(float(max(w, 0.05)), 3), round(float(max(d, 0.03)), 3), round(float(max(h, 0.05)), 3)), src


# ------------------------------------------------------------------ 5. placing

def _room_rect(scene):
    walls = objmod.walls_from_structure(scene.get("structure"))
    pos = {}
    for w in walls:
        if abs(w["b"]) < 1e-6:
            pos[(w["axis"], w["sign"])] = w["sign"] * w["a"]
    b = (scene.get("room") or {}).get("bounds") or {"min": [-2, 0, -2], "max": [2, 2.5, 2]}
    x0 = pos.get((0, -1.0), b["min"][0]); x1 = pos.get((0, 1.0), b["max"][0])
    z0 = pos.get((2, -1.0), b["min"][2]); z1 = pos.get((2, 1.0), b["max"][2])
    return x0, x1, z0, z1, walls


def _keep_clear(scene):
    """Rectangles (x0, x1, z0, z1) in front of doors and passages."""
    x0, x1, z0, z1, _ = _room_rect(scene)
    out = []
    for op in (scene.get("structure") or {}).get("openings", []):
        if op.get("kind") not in ("door", "passage"):
            continue
        wid, depth = op.get("wall", ""), 0.85
        if wid == "wall_+x" and "z" in op:
            out.append((x1 - depth, x1, *op["z"]))
        elif wid == "wall_-x" and "z" in op:
            out.append((x0, x0 + depth, *op["z"]))
        elif wid == "wall_+z" and "x" in op:
            out.append((*op["x"], z1 - depth, z1))
        elif wid == "wall_-z" and "x" in op:
            out.append((*op["x"], z0, z0 + depth))
    return out


def _fp(anchor, w, d, yaw):
    r = math.radians(yaw)
    c, s = math.cos(r), math.sin(r)
    out = []
    for qx, qz in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)):
        out.append([anchor[0] + c * qx + s * qz, anchor[2] - s * qx + c * qz])
    return out


def _probe(oid, w, d, h, y0=0.0):
    """A stand-in object (anchor at the origin, unturned) for the placement rules."""
    fp = _fp([0, 0, 0], w, d, 0)
    return {"id": oid, "anchor": [0.0, 0.0, 0.0], "size": [w, h, d], "yaw_deg": 0.0, "footprint": fp,
            "center": [0.0, h / 2, 0.0], "bottom": 0.0, "top": h,
            "original": {"center": [0.0, h / 2, 0.0], "yaw_deg": 0.0, "footprint": fp, "bottom": 0.0, "top": h},
            "placement": {"anchor": [0.0, 0.0, 0.0], "rotation_deg": 0.0}}


def find_spot(scene, w, d, h, near=None):
    """(anchor, yaw, description) of the best free spot, or raise PlaceError."""
    x0, x1, z0, z1, walls = _room_rect(scene)
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    clear = _keep_clear(scene)
    probe = _probe("__new__", w, d, h)
    trial = {**scene, "objects": scene["objects"] + [probe]}
    gap = 0.02
    cands = []

    def blocked_door(anchor, yaw):
        fp = np.array(_fp(anchor, w, d, yaw))
        lo, hi = fp.min(0), fp.max(0)
        return any(lo[0] < a1 and hi[0] > a0 and lo[1] < b1 and hi[1] > b0 for a0, a1, b0, b1 in clear)

    # against each wall, facing into the room
    for wall_id, axis_pos, yaw, along in (("wall_-z", ("z", z0), 0, (x0, x1)), ("wall_+z", ("z", z1), 180, (x0, x1)),
                                          ("wall_-x", ("x", x0), 90, (z0, z1)), ("wall_+x", ("x", x1), 270, (z0, z1))):
        ax, p = axis_pos
        inward = 1 if (wall_id.endswith("-z") or wall_id.endswith("-x")) else -1
        off = p + inward * (d / 2 + gap)
        a_lo, a_hi = along[0] + w / 2 + gap, along[1] - w / 2 - gap
        if a_hi < a_lo:
            continue
        mid = (a_lo + a_hi) / 2
        for t in np.arange(a_lo, a_hi + 1e-6, 0.05):
            anchor = [t, 0.0, off] if ax == "z" else [off, 0.0, t]
            score = abs(t - mid) * 0.5
            cands.append((score, anchor, yaw, wall_id))
    # anywhere on the floor
    for yaw in (0, 90):
        hx, hz = (w / 2, d / 2) if yaw == 0 else (d / 2, w / 2)
        for x in np.arange(x0 + hx + gap, x1 - hx - gap + 1e-6, 0.1):
            for z in np.arange(z0 + hz + gap, z1 - hz - gap + 1e-6, 0.1):
                cands.append((5 + math.hypot(x - cx, z - cz), [x, 0.0, z], yaw, None))
    if near is not None:
        cands = [(sc + 2.0 * math.hypot(a[0] - near[0], a[2] - near[2]), a, y, wl) for sc, a, y, wl in cands]
    cands.sort(key=lambda c: c[0] + (50 if blocked_door(c[1], c[2]) else 0))
    for i, (sc, anchor, yaw, wall_id) in enumerate(cands[:6000]):
        why = scene_edit.check(trial, [{"id": "__new__", "anchor": anchor, "rotation_deg": yaw}])
        if not why:
            return [round(v, 3) for v in anchor], yaw, wall_id
    # small things may stand on a table / cabinet top
    if w * d < 0.3 and h < 1.0:
        for s in sorted(scene["objects"], key=lambda o: -objmod.poly_area(o["footprint"])):
            if s["top"] > 1.4:
                continue
            anchor = [s["center"][0], s["top"], s["center"][2]]
            for yaw in (0, 90, 180, 270):
                why = scene_edit.check(trial, [{"id": "__new__", "anchor": anchor, "rotation_deg": yaw}])
                if not why:
                    return [round(v, 3) for v in anchor], yaw, s["id"]
    raise PlaceError(f"There's no free spot for a {w:.2f} × {d:.2f} m footprint in this room. "
                     "Move something out of the way, or check the size.")


# ------------------------------------------------------------------ all together

def add_from_photo(scene: dict, scan_dir: Path, data: bytes, name: str | None = None, kind: str | None = None,
                   dims_cm=(None, None, None), engine=None, segmenter=None, gpu_lock=None, guess_fn=None,
                   near=None) -> dict:
    """Adds the product to `scene` (one undoable edit) and writes its files. Returns a summary."""
    import cv2

    t0 = time.time()
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    except Exception:
        raise PlaceError("That isn't an image this server can read (use JPEG, PNG or WebP).")
    img.thumbnail((1280, 1280))
    rgb, mask, how = cut_out(img, segmenter, gpu_lock)
    ys, xs = np.nonzero(mask)
    pad = int(0.01 * max(mask.shape))
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
    crop, cmask = rgb[y0:y1, x0:x1], mask[y0:y1, x0:x1]
    my, mx = np.nonzero(cmask)
    aspect = (mx.max() - mx.min() + 1) / float(my.max() - my.min() + 1)

    kind = (kind or "").strip().lower() or None
    if kind == "auto":
        kind = None
    guess = None
    dims_cm = tuple(v if v and v > 0 else None for v in dims_cm)
    if guess_fn is not None and (kind is None or not all(dims_cm) or not name):
        try:
            buf = io.BytesIO()
            Image.fromarray(crop).save(buf, "JPEG", quality=88)
            guess = guess_fn(buf.getvalue(), name) or None
        except Exception:
            log.exception("Vision estimate failed; using typical sizes")
    kind = kind or kind_from_text(name) or (guess or {}).get("kind") or kind_from_text((guess or {}).get("label")) or "other"
    if kind not in KINDS:
        kind = kind_from_text(kind) or "other"
    label = (name or (guess or {}).get("label") or kind).strip()[:60]
    ceiling = (scene.get("structure") or {}).get("ceiling_height") or (scene.get("room") or {}).get("height")
    (w, d, h), size_src = resolve_size(aspect, kind, dims_cm, guess, ceiling)

    if kind in ROUND_KINDS:
        d = w
    relief = relief_from_depth(crop, cmask, engine, gpu_lock) if (engine is not None and kind not in ROUND_KINDS) else None
    anchor, yaw, where = find_spot(scene, w, d, h, near)
    oid = scene_edit.next_id(scene)

    if kind in ROUND_KINDS:
        d = w                                   # round: as deep as it is wide
        mesh = build_lathe(crop, cmask, w, h)
        relief_how = "turned around its middle (round)"
    else:
        mesh = build_mesh(crop, cmask, w, h, d, relief, KINDS[kind][3], cells=config.PRODUCT_CELLS)
        relief_how = "front surface from Depth Anything 3" if relief is not None else "flat front with rounded edges"
    r = math.radians(yaw)
    c, s = math.cos(r), math.sin(r)
    V = np.asarray(mesh.vertices)
    mesh.vertices = np.column_stack([c * V[:, 0] + s * V[:, 2], V[:, 1], -s * V[:, 0] + c * V[:, 2]])
    odir = scan_dir / "objects"
    odir.mkdir(parents=True, exist_ok=True)
    mesh.export(str(odir / f"{oid}.glb"))
    base = np.median(crop[cmask], axis=0)
    color = "#{:02x}{:02x}{:02x}".format(*[int(v) for v in base])
    # photos for the object list: the cut-out on the viewer's background, and with transparency
    cut = np.dstack([crop, (cmask * 255).astype(np.uint8)])
    Image.fromarray(cut, "RGBA").save(odir / f"{oid}_cut.png")
    bg = np.full_like(crop, (17, 26, 30))
    Image.fromarray(np.where(cmask[..., None], crop, bg)).save(odir / f"{oid}.jpg", quality=90)
    sil = outline(cmask, w, h)

    form = "round" if kind in ROUND_KINDS else KINDS[kind][3]
    prims = _primitives(form, w, d, h, color, c, s, yaw)
    center = [anchor[0], anchor[1] + h / 2, anchor[2]]
    fp = [[round(a, 3), round(b, 3)] for a, b in _fp(anchor, w, d, yaw)]
    o = {
        "id": oid, "label": label, "label_source": "you" if name else ("vision model" if guess else "product kind"),
        "shape_hint": f"added from a product photo ({kind})",
        "center": [round(v, 3) for v in center], "size": [w, h, d], "yaw_deg": float(yaw),
        "footprint": fp, "bottom": round(anchor[1], 3), "top": round(anchor[1] + h, 3), "color": color, "points": 0,
        "provenance": "inferred",
        "inferred": [f"shape from one product photo ({how}; {relief_how}); back and sides not seen",
                     f"size {w:.2f} × {d:.2f} × {h:.2f} m: width from {size_src['w']}, depth from {size_src['d']}, "
                     f"height from {size_src['h']}"],
        "crop": f"objects/{oid}.jpg", "cutout": f"objects/{oid}_cut.png", "views": [],
        "anchor": list(anchor), "placement": {"anchor": list(anchor), "rotation_deg": 0.0}, "moved": False,
        "model": f"objects/{oid}.glb", "model_kind": "mesh", "model_version": int(time.time() * 1000),
        "segmentation": how, "form": form, "primitives": prims,
        "product": {"kind": kind, "silhouette": sil, "mask": how, "relief": relief_how, "size_source": size_src,
                    "guess": guess},
    }
    o["original"] = {k: copy.deepcopy(o[k]) for k in ("center", "yaw_deg", "footprint", "bottom", "top")}
    scene_edit.add_object(scene, o)
    try:
        objmod.make_sheet(scene["objects"], scan_dir)
    except Exception:
        log.exception("Object sheet not updated")
    names = {x["id"]: x.get("label") or x["id"] for x in scene["objects"]}
    if where and where.startswith("wall"):
        nb = _nearest(scene, o)
        place = f"against {where.replace('_', ' ')}" + (f", next to #{scene_edit._num(nb)} {names[nb]}" if nb else "")
    elif where:
        place = f"on #{scene_edit._num(where)} {names[where]}"
    else:
        place = "on the floor" + (f", next to #{scene_edit._num(_nearest(scene, o))} {names[_nearest(scene, o)]}" if _nearest(scene, o) else "")
    log.info("Product %s (%s): %.2f×%.2f×%.2f m, %s, %s, %s in %.1fs", oid, label, w, d, h, how, relief_how, place,
             time.time() - t0)
    return {"id": oid, "label": label, "kind": kind, "size_m": [w, d, h], "size_source": size_src, "mask": how,
            "relief": relief_how, "placed": place, "seconds": round(time.time() - t0, 1)}


def _nearest(scene, o):
    best, bd = None, 0.6
    for s in scene["objects"]:
        if s["id"] == o["id"] or s["bottom"] > 0.03:
            continue
        a, b = np.array(o["footprint"]), np.array(s["footprint"])
        g = np.maximum(0.0, np.maximum(b.min(0) - a.max(0), a.min(0) - b.max(0)))
        dd = float(np.hypot(*g))
        if dd < bd:
            best, bd = s["id"], dd
    return best


def _primitives(form, w, d, h, color, c, s, yaw):
    dark = "#{:02x}{:02x}{:02x}".format(*[int(int(color[i:i + 2], 16) * 0.7) for i in (1, 3, 5)])

    def part(kind, qc, size, col, role):
        return {"type": kind, "role": role,
                "center": [round(c * qc[0] + s * qc[2], 3), round(qc[1], 3), round(-s * qc[0] + c * qc[2], 3)],
                "size": [round(v, 3) for v in size], "yaw_deg": float(yaw), "color": col}

    if form == "seat" and h > 0.5:
        ys = min(0.45, 0.55 * h)
        t = max(0.08, 0.2 * d)
        return [part("box", [0, ys / 2, 0], [w, ys, d], color, "seat"),
                part("box", [0, ys + (h - ys) / 2, -d / 2 + t / 2], [w, h - ys, t], color, "back")]
    if form == "table" and h > 0.3:
        th, lw = 0.04, min(0.06, 0.15 * min(w, d))
        out = [part("box", [0, h - th / 2, 0], [w, th, d], color, "top")]
        for sx in (-1, 1):
            for sz in (-1, 1):
                out.append(part("box", [sx * (w / 2 - lw), (h - th) / 2, sz * (d / 2 - lw)], [lw, h - th, lw], dark, "leg"))
        return out
    if form == "round":
        p = part("cylinder", [0, h / 2, 0], [w, h, w], color, "body")
        p["radius"] = round(w / 2, 3)
        return [p]
    return [part("box", [0, h / 2, 0], [w, h, d], color, "body")]
