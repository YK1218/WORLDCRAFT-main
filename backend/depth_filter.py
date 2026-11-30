"""Clean every depth map before it is turned into a mesh.

Why scans come out blurry and doubled:
  - "flying pixels": at the edge of a chair or monitor the depth jumps from the object to the wall
    behind it, and the pixels on that edge get depths in between. They become a smear of points in
    mid-air that the mesh turns into a skin between the object and the wall.
  - things that move (people walking, a chair someone pushes) are in a different place in every
    photo, so they are fused into ghostly copies.
  - glass, screens and shiny floors give each photo a different wrong depth.

Two checks fix most of it:
  1. edges: a pixel whose depth differs a lot from its neighbours is dropped (and its ring of
     neighbours), so silhouettes are cut cleanly instead of smeared.
  2. agreement between photos: each pixel is projected into a few neighbouring photos that look the
     same way. It is kept if at least two of them see a surface at the same depth (or the one or
     two that can check it agree). If a neighbour sees *through* that spot to something further
     away, the pixel was something that has since moved (or a reflection), and it is dropped.
     Pixels no other photo can check are kept.
Depth set to 0 means "no data"; the rest of the pipeline already ignores it.
"""
from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger("worldcraft.filter")


def edge_mask(depth: np.ndarray, rel: float = 0.05) -> np.ndarray:
    """True for pixels on a depth jump (> `rel`, relative) that lie behind the nearest neighbour:
    the smeared in-between pixels and the background's rim, not the front object's outline."""
    import cv2

    d = depth.astype(np.float32)
    valid = d > 0
    dmax = cv2.dilate(d, np.ones((3, 3), np.uint8))
    dd = np.where(valid, d, np.float32(1e9))
    dmin = cv2.erode(dd, np.ones((3, 3), np.uint8))
    jump = ((dmax - dmin) > rel * np.maximum(d, 1e-6)) & valid
    # keep the front surface (the object's own outline); drop the in-between and far-side pixels
    behind = (d - dmin) > 0.5 * rel * np.maximum(d, 1e-6)
    return jump & behind


def _neighbours(c2w: np.ndarray, k: int):
    """For every frame, up to k other frames that are close by and look roughly the same way."""
    pos = c2w[:, :3, 3]
    fwd = c2w[:, :3, 2]
    span = max(float(np.ptp(pos, axis=0).max()), 1e-6)
    out = []
    for i in range(len(c2w)):
        cos = fwd @ fwd[i]
        dist = np.linalg.norm(pos - pos[i], axis=1) / span
        score = cos - 0.5 * dist
        score[i] = -9
        score[cos < 0.35] = -9
        order = [j for j in np.argsort(-score) if score[j] > -9]
        out.append(order[:k])
    return out


def clean_frames(frames: list, unit: float = 1.0, k: int = 4, edge_rel: float = 0.05,
                 agree_rel: float = 0.03, stride: int = 1) -> dict:
    """frames: streaming Keyframe objects (depth, conf, K, c2w in one common frame).
    Edits their depth in place. Returns counts for the log / scene.json."""
    t0 = time.time()
    if not frames:
        return {}
    c2w = np.stack([f.c2w for f in frames])
    nbrs = _neighbours(c2w, k)
    total = dropped_edge = dropped_vote = 0
    new_depths = []
    for i, f in enumerate(frames):
        d = f.depth.copy()
        valid = (d > 0) & np.isfinite(d)
        total += int(valid.sum())
        e = edge_mask(d, edge_rel) & valid
        d[e] = 0
        dropped_edge += int(e.sum())

        js = nbrs[i]
        if js:
            H, W = d.shape
            ys, xs = np.nonzero(d > 0)
            if stride > 1:
                sel = (ys % stride == 0) & (xs % stride == 0)
                ys, xs = ys[sel], xs[sel]
            z = d[ys, xs]
            cam = (np.linalg.inv(f.K) @ np.stack([xs, ys, np.ones_like(xs)], 0).astype(np.float64)) * z[None]
            Pw = f.c2w[:3, :3] @ cam + f.c2w[:3, 3:4]
            agree = np.zeros(len(z), np.int16)
            seen = np.zeros(len(z), np.int16)
            through = np.zeros(len(z), np.int16)
            for j in js:
                g = frames[j]
                w2c = np.linalg.inv(g.c2w)
                pc = w2c[:3, :3] @ Pw + w2c[:3, 3:4]
                zj = pc[2]
                ok = zj > 1e-3
                uj = np.round(g.K[0, 0] * pc[0] / np.maximum(zj, 1e-6) + g.K[0, 2]).astype(np.int64)
                vj = np.round(g.K[1, 1] * pc[1] / np.maximum(zj, 1e-6) + g.K[1, 2]).astype(np.int64)
                Hj, Wj = g.depth.shape
                ok &= (uj >= 0) & (uj < Wj) & (vj >= 0) & (vj < Hj)
                idx = np.flatnonzero(ok)
                dj = g.depth[vj[idx], uj[idx]]
                has = dj > 0
                idx, dj = idx[has], dj[has]
                r = (zj[idx] - dj) / dj
                band = agree_rel + 0.01 * unit / np.maximum(dj, 1e-6)
                same = np.abs(r) < band
                agree[idx[same]] += 1
                # behind the neighbour's surface (r > band) = hidden there: that photo can't judge it
                seen[idx[r < band]] += 1
                # the neighbour looks straight through where this point should be: it isn't there now
                through[idx[r < -(3 * agree_rel + 0.05 * unit / np.maximum(dj, 1e-6))]] += 1
            keep = np.ones(len(z), bool)
            checked = seen > 0
            keep[checked] = (agree[checked] >= np.minimum(2, seen[checked])) & (through[checked] <= agree[checked])
            drop = ~keep
            d[ys[drop], xs[drop]] = 0
            dropped_vote += int(drop.sum())
        new_depths.append(d)
    for f, d in zip(frames, new_depths):   # only after every frame was checked against the originals
        f.depth = d
        f.room_pts = None
    info = {"pixels": total, "dropped_edges": dropped_edge, "dropped_inconsistent": dropped_vote,
            "kept_percent": round(100.0 * (total - dropped_edge - dropped_vote) / max(total, 1), 1),
            "seconds": round(time.time() - t0, 1)}
    log.info("Depth clean-up: %.1f%% kept (%d edge pixels, %d that other photos disagree with) in %.1fs",
             info["kept_percent"], dropped_edge, dropped_vote, info["seconds"])
    return info
