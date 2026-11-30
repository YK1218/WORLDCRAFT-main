"""Split the finished room into separate objects (WORLDCRAFT scene contract: objects + relationships).

This is not a detailed model. The goal is one box per thing in the room, plus the photo that
shows it best, so a vision model can name each one ("chair", "lamp", "laptop") afterwards.

1. Floor (y = 0), ceiling and walls are taken out. A wall is the outermost dense vertical slab on
   each side of the wall-aligned room frame, fitted as a line so a slightly skewed frame still works.
2. What's left is voxelised (3 cm) and split into connected clusters.
3. A cluster with a broad flat top (table, desk, shelf, bed) is split again: smaller clusters
   standing on that top become their own objects, "on" the one below. Things that run along the
   whole top (a sofa's backrest, a desk hutch) stay part of the cluster.
4. Each object gets an oriented box, a shape hint, its relationships (on / against / next to),
   and its best keyframes, with a crop of the best one in objects/obj_NN.jpg and a contact sheet
   of all of them in objects/sheet.jpg.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

log = logging.getLogger("worldcraft.objects")


# ------------------------------------------------------------------ segmentation

def segment(pts: np.ndarray, cols: np.ndarray, unit: float = 1.0, floor_found: bool = True,
            voxel_m: float = 0.03, min_size_m: float = 0.08, ref_xz=(0.0, 0.0)) -> dict:
    """pts/cols: the final point cloud in the room frame (y up, floor at y = 0)."""
    from scipy import ndimage

    u = float(unit)
    empty = {"objects": [], "relationships": [], "structure": {"walls": []}, "_samples": [], "_points": [],
             "_walls": [], "_floor_cut": 0.04 * float(unit), "_unit": float(unit)}
    if len(pts) < 500:
        return empty
    pts = np.asarray(pts, np.float32)
    cols = np.asarray(cols, np.uint8)
    y = pts[:, 1]
    top = float(np.percentile(y, 99.5))
    floor_cut = _floor_cut(y, u, floor_found)
    ceil_cut = top - 0.12 * u
    body = (y > floor_cut) & (y < ceil_cut)
    P, C = pts[body], cols[body]
    if len(P) < 200:
        return empty

    # walls
    band = (P[:, 1] > floor_cut + 0.2 * u) & (P[:, 1] < ceil_cut - 0.15 * u)
    walls, keep = [], np.ones(len(P), bool)
    for axis in (0, 2):
        for sign in (1.0, -1.0):
            w = _find_wall(P, band, axis, sign, u, floor_cut, ceil_cut)
            if w is not None:
                keep &= _wall_dist(P, w) < -w["margin"]
                walls.append(w)
    Q, QC = P[keep], C[keep]
    if len(Q) < 100:
        return {**empty, "structure": _structure(walls, top)}

    # voxel clusters
    v = voxel_m * u
    lo = Q.min(axis=0)
    idx = np.floor((Q - lo) / v).astype(np.int64)
    dims = idx.max(axis=0) + 1
    while np.prod(dims) > 12_000_000:   # very large rooms: coarser voxels
        v *= 1.25
        idx = np.floor((Q - lo) / v).astype(np.int64)
        dims = idx.max(axis=0) + 1
    flat = np.ravel_multi_index(idx.T, dims)
    uniq, cnt = np.unique(flat, return_counts=True)
    min_pts = max(2, int(0.06 * np.median(cnt)))
    occ = np.zeros(int(np.prod(dims)), bool)
    occ[uniq[cnt >= min_pts]] = True
    occ = occ.reshape(dims)
    s26 = np.ones((3, 3, 3), bool)
    occ = occ | ndimage.binary_closing(occ, structure=s26)   # bridge 3 cm holes in a surface
    lab, n = ndimage.label(occ, structure=s26)
    point_lab = lab.reshape(-1)[flat]

    parts = []   # (point mask, support dict | None, broad level height | None)
    min_vox = 10
    room_h = ceil_cut - floor_cut
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        sub = lab[sl] == k
        vox = np.argwhere(sub) + np.array([s.start for s in sl])
        if len(vox) < min_vox:
            continue
        ext = (vox.max(axis=0) - vox.min(axis=0) + 1) * v
        if ext.max() < min_size_m * u:
            continue
        mask = point_lab == k
        if mask.sum() < 60:
            continue
        # floor-to-ceiling thin slabs: leftover wall or a partition, not an object
        if ext[1] > 0.75 * room_h and max(ext[0], ext[2]) > 1.2 * u and min(ext[0], ext[2]) < 0.2 * u:
            continue
        level = _broad_level(vox, v, lo[1], u)
        items = _items_on_top(vox, level, v, u, min_size_m) if level is not None else []
        if items:
            item_lab = np.zeros(len(Q), np.int32)
            vk = np.ravel_multi_index(vox.T, dims)
            for j, it in enumerate(items, start=1):
                on_it = np.isin(flat, vk[it])
                item_lab[on_it & mask] = j
            base_mask = mask & (item_lab == 0)
            support = {"height": float(lo[1] + (level[0] + 1) * v), "base": len(parts)}
            parts.append((base_mask, None, level))
            for j in range(1, len(items) + 1):
                parts.append((item_lab == j, support, None))
        else:
            parts.append((mask, None, level))
    parts = _merge_surface_patches(parts, Q, u, floor_cut)
    parts = _merge_fragments(parts, Q, QC, u)

    objects, samples, full, base_of = [], [], [], {}
    rng = np.random.default_rng(0)
    for pi, (mask, support, level) in enumerate(parts):
        if mask is None:
            continue
        Pp, Cp = Q[mask], QC[mask]
        if len(Pp) < 40:
            continue
        rec = _describe(Pp, Cp, u, floor_cut, support, level, lo[1], v)
        if rec is None:
            continue
        rec["_part"] = pi
        if support is not None:
            rec["_base_part"] = support["base"]
        objects.append(rec)
        samples.append(Pp[rng.choice(len(Pp), min(len(Pp), 300), replace=False)])
        full.append((Pp, Cp))

    # number them clockwise from the start direction, as seen from the scan spot
    rx, rz = ref_xz
    order = sorted(range(len(objects)), key=lambda i: (math.degrees(math.atan2(
        objects[i]["center"][0] - rx, -(objects[i]["center"][2] - rz))) % 360.0))
    objects = [objects[i] for i in order]
    samples = [samples[i] for i in order]
    full = [full[i] for i in order]
    for n_, o in enumerate(objects, start=1):
        o["id"] = f"obj_{n_:02d}"
        base_of[o["_part"]] = o["id"]

    rels = _relationships(objects, walls, base_of, u)
    for o in objects:
        o.pop("_part", None)
        o.pop("_base_part", None)
    log.info("Objects: %d found (%d walls taken out)", len(objects), len(walls))
    return {"objects": objects, "relationships": rels, "structure": _structure(walls, top), "_samples": samples,
            "_points": full, "_walls": walls, "_floor_cut": floor_cut, "_unit": u}


def _merge_surface_patches(parts, Q, u, floor_cut):
    """A thin flat patch hanging in the air can't be an object on its own: it is the far part
    of a table top or shelf, cut off by the shadow of something standing on it. Join it to the
    nearest cluster whose top is at the same height."""
    info = []
    for mask, support, _ in parts:
        P = Q[mask]
        if len(P) < 20:
            info.append(None)
            continue
        info.append({"top": float(np.percentile(P[:, 1], 99)), "bot": float(np.percentile(P[:, 1], 1)),
                     "lo": P[:, [0, 2]].min(axis=0), "hi": P[:, [0, 2]].max(axis=0),
                     "item": support is not None, "n": len(P)})
    out = [list(p) for p in parts]
    for i, a in enumerate(info):
        if a is None or a["item"]:
            continue
        if not (a["top"] - a["bot"] < 0.08 * u and a["bot"] > floor_cut + 0.1 * u):
            continue
        best, best_gap = None, 0.6 * u
        for j, b in enumerate(info):
            if j == i or b is None or b["item"] or out[j][0] is None:
                continue
            if abs(b["top"] - a["top"]) > 0.04 * u or b["n"] < a["n"]:
                continue
            g = np.maximum(0.0, np.maximum(b["lo"] - a["hi"], a["lo"] - b["hi"]))
            gap = float(np.hypot(*g))
            if gap < best_gap:
                best, best_gap = j, gap
        if best is not None:
            out[best][0] = out[best][0] | out[i][0]
            out[i][0] = None
    return [tuple(p) for p in out]


def _merge_fragments(parts, Q, QC, u):
    """A small piece right next to a much bigger cluster of the same colour is part of it (a side
    face seen at a grazing angle, split off by a gap in the depth). Items on surfaces are kept."""
    info = []
    for mask, support, _ in parts:
        if mask is None or support is not None:
            info.append(None)
            continue
        P = Q[mask]
        info.append({"lo": P.min(axis=0), "hi": P.max(axis=0), "n": len(P),
                     "rgb": np.median(QC[mask], axis=0).astype(float)})
    out = [list(p) for p in parts]
    for i in sorted(range(len(info)), key=lambda k: info[k]["n"] if info[k] else 0):
        a = info[i]
        if a is None or out[i][0] is None:
            continue
        best, best_gap = None, 0.08 * u
        for j, b in enumerate(info):
            if j == i or b is None or out[j][0] is None or b["n"] < 6 * a["n"]:
                continue
            if np.abs(a["rgb"] - b["rgb"]).max() > 40:
                continue
            g = np.maximum(0.0, np.maximum(b["lo"] - a["hi"], a["lo"] - b["hi"]))
            gap = float(np.linalg.norm(g))
            if gap < best_gap:
                best, best_gap = j, gap
        if best is not None:
            out[best][0] = out[best][0] | out[i][0]
            info[best]["lo"] = np.minimum(info[best]["lo"], a["lo"])
            info[best]["hi"] = np.maximum(info[best]["hi"], a["hi"])
            info[best]["n"] += a["n"]
            out[i][0] = None
    return [tuple(p) for p in out]


def _floor_cut(y, u, floor_found):
    if floor_found:
        near = y[np.abs(y) < 0.1 * u]
        if len(near) > 200:
            med = float(np.median(near))
            mad = 1.4826 * float(np.median(np.abs(near - med)))
            return float(np.clip(med + 3.5 * mad + 0.01 * u, 0.025 * u, 0.08 * u))
        return 0.04 * u
    return float(np.percentile(y, 2)) + 0.05 * u


def _robust_line(o, q, iters: int = 5):
    """q ≈ a + b·o, Huber-weighted."""
    A = np.stack([np.ones_like(o), o], 1).astype(np.float64)
    q = q.astype(np.float64)
    w = np.ones(len(o))
    coef = np.array([float(np.median(q)), 0.0])
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A * w[:, None], q * w, rcond=None)
        r = q - A @ coef
        s = 1.4826 * float(np.median(np.abs(r))) + 1e-9
        w = np.sqrt(1.0 / np.maximum(1.0, np.abs(r) / (1.5 * s)))
    return float(coef[0]), float(coef[1])


def _find_wall(P, band, axis, sign, u, lo, hi):
    B = P[band]
    if len(B) < 400:
        return None
    other = 2 - axis
    q = sign * B[:, axis]
    edge = float(np.percentile(q, 98.0))
    sel = np.abs(q - edge) < 0.15 * u
    if sel.sum() < 100:
        return None
    o, qq = B[sel, other], q[sel]
    a, b = _robust_line(o, qq)
    if abs(b) > 0.13:          # > ~7° off the room axes: not one of this room frame's walls
        return None
    r = qq - (a + b * o)
    mad = 1.4826 * float(np.median(np.abs(r)))
    inl = np.abs(r) < max(2.5 * mad, 0.03 * u)
    if inl.sum() < 0.02 * len(B):
        return None
    S = B[sel][inl]
    ext_o = float(np.percentile(S[:, other], 98) - np.percentile(S[:, other], 2))
    ext_y = float(np.percentile(S[:, 1], 98) - np.percentile(S[:, 1], 2))
    band_h = (hi - 0.15 * u) - (lo + 0.2 * u)
    if ext_o < 0.8 * u or ext_y < 0.55 * band_h:
        return None
    beyond = float(np.mean(q - (a + b * B[:, other]) > max(3 * mad, 0.06 * u)))
    if beyond > 0.03:
        return None
    margin = float(np.clip(3.0 * mad + 0.02 * u, 0.04 * u, 0.15 * u))
    o_lo, o_hi = float(np.percentile(S[:, other], 1)), float(np.percentile(S[:, other], 99))
    return {"id": f"wall_{'+' if sign > 0 else '-'}{'x' if axis == 0 else 'z'}", "axis": axis, "sign": sign,
            "a": a, "b": b, "margin": margin, "span": [o_lo, o_hi]}


def _wall_dist(P, w):
    """Signed distance past the wall's centre line (+ = further out than the wall)."""
    other = 2 - w["axis"]
    return w["sign"] * P[:, w["axis"]] - (w["a"] + w["b"] * P[:, other])


def _structure(walls, top):
    out = []
    for w in walls:
        axis = "xz"[w["axis"] // 2]
        normal = [0.0, 0.0, 0.0]
        normal[w["axis"]] = -w["sign"]   # pointing into the room
        mid = 0.5 * (w["span"][0] + w["span"][1])
        out.append({"id": w["id"], "axis": axis, "position": round(w["sign"] * (w["a"] + w["b"] * mid), 3),
                    "normal": normal, "tilt_deg": round(math.degrees(math.atan(w["b"])), 2),
                    "span": [round(s, 3) for s in w["span"]],
                    # exact line: sign*p[axis] = a + b*p[other]; "margin" = half the wall's thickness in the scan
                    "fit": {"axis_index": w["axis"], "sign": w["sign"], "a": round(w["a"], 4), "b": round(w["b"], 5),
                            "margin": round(w["margin"], 4)}})
    return {"floor_y": 0.0, "ceiling_height": round(float(top), 3), "walls": out}


def _broad_level(vox, v, y0, u):
    """Highest voxel layer that covers much of the cluster's footprint (a table top, a seat, a
    shelf). Returns (layer index, footprint cells, cells at that layer) or None."""
    foot = np.unique(vox[:, 0] * 1_000_003 + vox[:, 2])
    nF = len(foot)
    if nF * v * v < 0.08 * u * u:
        return None
    ys, cnt = np.unique(vox[:, 1], return_counts=True)
    heights = y0 + (ys + 0.5) * v
    ok = (cnt >= 0.4 * nF) & (heights > 0.25 * u)
    if not ok.any():
        return None
    j = int(np.flatnonzero(ok)[-1])
    return int(ys[j]), int(nF), int(cnt[j])


def _items_on_top(vox, level, v, u, min_size_m):
    """Clusters standing on a broad level: index arrays into vox, one per item."""
    from scipy import ndimage

    s_iy, _, n_level = level
    # skip the layer right above the top too: a flat surface often straddles two voxel layers
    above = np.flatnonzero(vox[:, 1] > s_iy + 1)
    if len(above) < 8:
        return []
    A = vox[above]
    base_ext = vox[:, [0, 2]].max(axis=0) - vox[:, [0, 2]].min(axis=0) + 1
    mn = A.min(axis=0)
    grid = np.zeros(A.max(axis=0) - mn + 1, bool)
    grid[tuple((A - mn).T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    al = lab[tuple((A - mn).T)]
    items = []
    for k in range(1, n + 1):
        sel = above[al == k]
        if len(sel) < 8:
            continue
        c = vox[sel]
        ext = c[:, [0, 2]].max(axis=0) - c[:, [0, 2]].min(axis=0) + 1
        foot = len(np.unique(c[:, 0] * 1_000_003 + c[:, 2]))
        tall = (c[:, 1].max() - c[:, 1].min() + 1) * v
        if max(ext.max() * v, tall) < min_size_m * u:
            continue
        if foot <= 0.5 * n_level and ext[0] <= 0.75 * base_ext[0] and ext[1] <= 0.75 * base_ext[1]:
            items.append(sel)
    return items


def _describe(Pp, Cp, u, floor_cut, support, level, y0, v):
    import cv2

    ylo = float(np.percentile(Pp[:, 1], 1))
    yhi = float(np.percentile(Pp[:, 1], 99.5))
    on_floor = support is None and ylo < floor_cut + 0.06 * u
    bottom_inferred = False
    if on_floor:
        ylo = 0.0
    elif support is not None:
        ylo = support["height"]
    xz = Pp[:, [0, 2]]
    lo, hi = np.percentile(xz, 1, axis=0), np.percentile(xz, 99, axis=0)
    xz = xz[np.all((xz >= lo) & (xz <= hi), axis=1)]
    if len(xz) < 5:
        return None
    rect = cv2.minAreaRect(xz.astype(np.float32))
    box = cv2.boxPoints(rect).astype(np.float64)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    sx, sz = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    alpha = math.degrees(math.atan2(e1[1], e1[0]))
    while alpha > 45:
        alpha -= 90
        sx, sz = sz, sx
    while alpha <= -45:
        alpha += 90
        sx, sz = sz, sx
    sx, sz = max(sx, 0.02 * u), max(sz, 0.02 * u)
    cx, cz = float(rect[0][0]), float(rect[0][1])
    area = sx * sz / (u * u)
    if not on_floor and support is None and area >= 0.15 and ylo < 1.0 * u:
        # Only its top was seen (sides/legs hidden from this spot). Something this big and low
        # is almost always standing on the floor: extend it down, flagged as inferred.
        ylo, on_floor, bottom_inferred = 0.0, True, True
    h = max(yhi - ylo, 0.02 * u)

    hint = "object"
    top_h = None if level is None else float(y0 + (level[0] + 0.5) * v) / u
    if h / u > 1.3 and area < 1.2:
        hint = "tall (cabinet, shelf, wardrobe, fridge…)"
    elif top_h is not None and 0.6 <= top_h <= 1.15 and area >= 0.25:
        hint = f"flat top at {top_h:.2f} (table, desk, counter…)"
    elif top_h is not None and 0.3 <= top_h < 0.6 and area >= 0.15:
        hint = "seat-height surface (chair, sofa, bed, stool…)"
    elif max(sx, sz, h) / u < 0.45:
        hint = "small item"
    if support is not None and hint == "object":
        hint = "item on a surface"

    rgb = np.median(Cp, axis=0).astype(int)
    return {
        "id": None,
        "label": None,                 # filled in by a vision model from the crop / views
        "label_source": None,
        "shape_hint": hint,
        "center": [round(cx, 3), round(ylo + h / 2, 3), round(cz, 3)],
        "size": [round(sx, 3), round(h, 3), round(sz, 3)],
        "yaw_deg": round(-alpha, 2),   # rotation about +y applied to size [x, y, z]
        "footprint": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in box],
        "bottom": round(ylo, 3),
        "top": round(ylo + h, 3),
        "color": "#{:02x}{:02x}{:02x}".format(*[int(c) for c in rgb]),
        "points": int(len(Pp)),
        "provenance": "observed",
        "inferred": ["bottom (extended to the floor; only the top was seen)"] if bottom_inferred else [],
    }


def _relationships(objects, walls, base_of, u):
    rels = []
    for o in objects:
        if "_base_part" in o and o["_base_part"] in base_of:
            rels.append({"subject": o["id"], "predicate": "on", "object": base_of[o["_base_part"]]})
        elif o["bottom"] <= 0.0:
            rels.append({"subject": o["id"], "predicate": "on", "object": "floor"})
        fp = np.array(o["footprint"])
        P3 = np.column_stack([fp[:, 0], np.zeros(4), fp[:, 1]])
        for w in walls:
            gap = float(-_wall_dist(P3, w).max())   # from the nearest corner to the wall line
            if gap < 0.15 * u + w["margin"]:
                rels.append({"subject": o["id"], "predicate": "against", "object": w["id"]})
    floor_objs = [o for o in objects if o["bottom"] <= 0.0]
    for i, a in enumerate(floor_objs):
        fa = np.array(a["footprint"])
        for b in floor_objs[i + 1:]:
            fb = np.array(b["footprint"])
            g = np.maximum(0.0, np.maximum(fb.min(0) - fa.max(0), fa.min(0) - fb.max(0)))
            if float(np.hypot(*g)) < 0.3 * u:
                rels.append({"subject": a["id"], "predicate": "next_to", "object": b["id"]})
    return rels


# ------------------------------------------------------------------ best views and crops

def attach_views(result: dict, frames: list, T: np.ndarray, out_dir: Path, unit: float = 1.0,
                 use_original: bool = True, crop_max: int = 448, keep_existing: bool = False) -> None:
    """For every object: the keyframes that show it best (box in each photo), a crop of the best
    one (objects/obj_NN.jpg) and a numbered contact sheet of all crops (objects/sheet.jpg)."""
    from PIL import Image

    samples = result.pop("_samples", [])
    objs = result["objects"]
    if not objs or not frames:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    if not keep_existing:
        for old in list(out_dir.glob("obj_*.jpg")) + list(out_dir.glob("obj_*.png")) + list(out_dir.glob("obj_*.glb")) \
                + list(out_dir.glob("obj_*.ply")):
            old.unlink()
    cams = [(f, np.linalg.inv(T @ f.c2w)) for f in frames]
    crops = []
    for o, S in zip(objs, samples):
        cands = []
        for f, M in cams:
            pc = S @ M[:3, :3].T + M[:3, 3]
            z = pc[:, 2]
            front = z > 0.05 * unit
            if front.sum() < 0.3 * len(S):
                continue
            H, W = f.depth.shape
            zz = np.maximum(z, 1e-6)
            uu = f.K[0, 0] * pc[:, 0] / zz + f.K[0, 2]
            vv = f.K[1, 1] * pc[:, 1] / zz + f.K[1, 2]
            ins = front & (uu >= 0) & (uu <= W - 1) & (vv >= 0) & (vv <= H - 1)
            if ins.sum() < 0.3 * len(S):
                continue
            d = f.depth[vv[ins].astype(int), uu[ins].astype(int)]
            vis = ins.copy()
            vis[ins] = (d > 0) & (z[ins] <= d * 1.05 + 0.05 * unit)
            frac = float(vis.mean())
            if frac < 0.25:
                continue
            x0, x1 = np.percentile(uu[vis], [1, 99])
            y0, y1 = np.percentile(vv[vis], [1, 99])
            area = (x1 - x0) * (y1 - y0) / (W * H)
            off = math.hypot(((x0 + x1) / 2 - W / 2) / (W / 2), ((y0 + y1) / 2 - H / 2) / (H / 2))
            touches = x0 < 2 or y0 < 2 or x1 > W - 3 or y1 > H - 3
            score = frac * min(1.0, area / 0.06) * (0.55 + 0.45 * (1 - min(1.0, off / 1.2)))
            score *= (0.6 if touches else 1.0) * (0.5 if area > 0.75 else 1.0)
            cands.append((score, f, (x0, y0, x1, y1), frac))
        cands.sort(key=lambda c: -c[0])
        views = []
        for score, f, (x0, y0, x1, y1), frac in cands[:3]:
            H, W = f.depth.shape
            if use_original:
                try:
                    with Image.open(f.path) as im:
                        w0, h0 = im.size
                except OSError:
                    w0, h0 = W, H
            else:
                w0, h0 = W, H
            sx, sy = w0 / W, h0 / H
            views.append({"kf": int(f.idx), "frame": f"frames/{f.path.name}", "frame_size": [int(w0), int(h0)],
                          "bbox": [int(x0 * sx), int(y0 * sy), int(math.ceil(x1 * sx)), int(math.ceil(y1 * sy))],
                          "visible": round(frac, 2), "score": round(float(score), 3)})
        o["views"] = views
        o["crop"] = None
        if not views:
            continue
        best = cands[0][1]
        try:
            img = Image.open(best.path).convert("RGB") if use_original else Image.fromarray(best.image)
        except OSError:
            img = Image.fromarray(best.image)
        bx = views[0]["bbox"]
        bw, bh = bx[2] - bx[0], bx[3] - bx[1]
        pad = int(0.12 * max(bw, bh)) + 6
        box = (max(0, bx[0] - pad), max(0, bx[1] - pad), min(img.width, bx[2] + pad), min(img.height, bx[3] + pad))
        crop = img.crop(box)
        scale = min(crop_max / max(crop.size), max(1.0, 192 / max(crop.size)))
        if scale != 1.0:
            crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.BICUBIC)
        name = f"{o['id']}.jpg"
        crop.save(out_dir / name, quality=90)
        o["crop"] = f"objects/{name}"
        crops.append((o["id"], crop))
    if crops and not keep_existing:
        _contact_sheet(crops, out_dir / "sheet.jpg")
        result["sheet"] = "objects/sheet.jpg"


def make_sheet(objs: list[dict], scan_dir: Path) -> str | None:
    """Contact sheet of every object's photo (the cut-out when SAM made one)."""
    from PIL import Image

    crops = []
    for o in objs:
        rel = o.get("cutout") or o.get("crop")
        if not rel:
            continue
        try:
            im = Image.open(scan_dir / rel)
            if im.mode == "RGBA":
                bg = Image.new("RGB", im.size, (17, 26, 30))
                bg.paste(im, mask=im.split()[3])
                im = bg
            crops.append((o["id"], im.convert("RGB")))
        except OSError:
            continue
    if not crops:
        return None
    _contact_sheet(crops, scan_dir / "objects" / "sheet.jpg")
    return "objects/sheet.jpg"


def _contact_sheet(crops, path: Path, cell: int = 224, ncol: int = 4):
    from PIL import Image, ImageDraw, ImageFont

    rows = (len(crops) + ncol - 1) // ncol
    sheet = Image.new("RGB", (ncol * cell, rows * cell), (17, 26, 30))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    for i, (oid, im) in enumerate(crops):
        t = im.copy()
        t.thumbnail((cell - 8, cell - 8))
        x, y = (i % ncol) * cell, (i // ncol) * cell
        sheet.paste(t, (x + (cell - t.width) // 2, y + (cell - t.height) // 2))
        label = str(int(oid.split("_")[1]))
        draw.rectangle([x + 4, y + 4, x + 40, y + 32], fill=(255, 138, 61))
        draw.text((x + 10, y + 6), label, fill=(26, 13, 4), font=font)
    sheet.save(path, quality=88)


# ------------------------------------------------------------------ helpers for refinement and editing

def walls_from_structure(structure: dict) -> list[dict]:
    """Rebuild the wall lines saved in scene.json["structure"]."""
    out = []
    for w in (structure or {}).get("walls", []):
        f = w.get("fit")
        if not f:
            continue
        out.append({"id": w["id"], "axis": int(f["axis_index"]), "sign": float(f["sign"]), "a": float(f["a"]),
                    "b": float(f["b"]), "margin": float(f["margin"]), "span": w.get("span", [0, 0])})
    return out


def refit_box(o: dict, P: np.ndarray, u: float = 1.0) -> None:
    """Update an object's box from a new set of its points, keeping how its bottom was decided."""
    import cv2

    if len(P) < 10:
        return
    xz = P[:, [0, 2]]
    lo, hi = np.percentile(xz, 1, axis=0), np.percentile(xz, 99, axis=0)
    xz = xz[np.all((xz >= lo) & (xz <= hi), axis=1)]
    if len(xz) < 5:
        return
    rect = cv2.minAreaRect(xz.astype(np.float32))
    box = cv2.boxPoints(rect).astype(np.float64)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    sx, sz = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    alpha = math.degrees(math.atan2(e1[1], e1[0]))
    while alpha > 45:
        alpha -= 90
        sx, sz = sz, sx
    while alpha <= -45:
        alpha += 90
        sx, sz = sz, sx
    ylo = float(o["bottom"])
    yhi = max(float(np.percentile(P[:, 1], 99.5)), ylo + 0.02 * u)
    h = yhi - ylo
    o.update({
        "center": [round(float(rect[0][0]), 3), round(ylo + h / 2, 3), round(float(rect[0][1]), 3)],
        "size": [round(max(sx, 0.02 * u), 3), round(h, 3), round(max(sz, 0.02 * u), 3)],
        "yaw_deg": round(-alpha, 2),
        "footprint": [[round(float(q[0]), 3), round(float(q[1]), 3)] for q in box],
        "top": round(yhi, 3),
        "points": int(len(P)),
    })


def point_in_poly(x, z, poly) -> bool:
    inside = False
    n = len(poly)
    for i in range(n):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % n]
        if (z1 > z) != (z2 > z) and x < (x2 - x1) * (z - z1) / (z2 - z1 + 1e-12) + x1:
            inside = not inside
    return inside


def poly_area(poly) -> float:
    a = 0.0
    for i in range(len(poly)):
        x1, z1 = poly[i]
        x2, z2 = poly[(i + 1) % len(poly)]
        a += x1 * z2 - x2 * z1
    return abs(a) / 2


def support_of(o: dict, objects: list[dict], u: float = 1.0, exclude=()) -> str | None:
    """What an object stands on, from the boxes: "floor", another object's id, or None (hanging)."""
    if o["bottom"] <= 0.03 * u:
        return "floor"
    cx, cz = o["center"][0], o["center"][2]
    best, best_dy = None, 0.08 * u
    for s in objects:
        if s["id"] == o["id"] or s["id"] in exclude:
            continue
        dy = abs(s["top"] - o["bottom"])
        if dy < best_dy and point_in_poly(cx, cz, s["footprint"]):
            best, best_dy = s["id"], dy
    return best


def relationships_from_boxes(objects: list[dict], walls: list[dict], u: float = 1.0) -> list[dict]:
    """on / against / next_to, from the current boxes (used after SAM refinement and after every move)."""
    rels = []
    for o in objects:
        sup = support_of(o, objects, u)
        if sup:
            rels.append({"subject": o["id"], "predicate": "on", "object": sup})
        fp = np.array(o["footprint"])
        P3 = np.column_stack([fp[:, 0], np.zeros(4), fp[:, 1]])
        for w in walls:
            gap = float(-_wall_dist(P3, w).max())
            if gap < 0.15 * u + w["margin"]:
                rels.append({"subject": o["id"], "predicate": "against", "object": w["id"]})
    floor_objs = [o for o in objects if o["bottom"] <= 0.03 * u]
    for i, a in enumerate(floor_objs):
        fa = np.array(a["footprint"])
        for b in floor_objs[i + 1:]:
            fb = np.array(b["footprint"])
            g = np.maximum(0.0, np.maximum(fb.min(0) - fa.max(0), fa.min(0) - fb.max(0)))
            if float(np.hypot(*g)) < 0.3 * u:
                rels.append({"subject": a["id"], "predicate": "next_to", "object": b["id"]})
    return rels
