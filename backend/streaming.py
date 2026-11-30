"""Incremental reconstruction: every keyframe ends up in one consistent map.

Depth Anything 3 runs on small overlapping chunks (a few frames already in the map plus the
new ones). Each chunk comes back in its own coordinate frame and scale, so it is stitched in
with a robust Sim(3) fit on the frames the chunk shares with the map. Older frames that look
the same way as the newest one are added as "revisit anchors", which pulls the map back
together when you return to an area (loop closure).

The room frame is fixed once the floor is found: y is up, the floor is y = 0, the origin is
on the floor under the first camera, and -z is the direction you faced when the scan started.
That keeps the top-view map steady while you scan.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from . import geometry

log = logging.getLogger("worldcraft.stream")


def _hom(m: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[: m.shape[0], : m.shape[1]] = m
    return out


@dataclass
class Keyframe:
    idx: int
    path: Path
    depth: np.ndarray            # (H, W) in map scale
    conf: np.ndarray | None
    sky: np.ndarray | None
    K: np.ndarray                # (3, 3)
    c2w: np.ndarray              # (4, 4) map frame (DA3 frame of the first chunk)
    image: np.ndarray            # (H, W, 3) uint8
    chunk: int
    conf_cut: float = 0.0        # this frame's confidence threshold
    room_pts: np.ndarray | None = field(default=None, repr=False)   # cached preview points
    room_cols: np.ndarray | None = field(default=None, repr=False)


def _fit_shape(shape, depth, conf, sky, image, K):
    """Resize one frame's outputs to the map's standard size (e.g. after an out-of-memory retry
    at a lower resolution) and scale the intrinsics to match."""
    H, W = shape
    h, w = depth.shape
    if (h, w) == (H, W):
        return depth, conf, sky, image, K
    import cv2

    sx, sy = W / w, H / h
    K = K.copy()
    K[0, :] *= sx
    K[1, :] *= sy
    depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_NEAREST)
    conf = None if conf is None else cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
    sky = None if sky is None else cv2.resize(sky.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    image = cv2.resize(image, (W, H), interpolation=cv2.INTER_LINEAR)
    return depth, conf, sky, image, K


def backproject(depth, K, c2w, ys, xs):
    d = depth[ys, xs]
    pix = np.stack([xs, ys, np.ones_like(xs)], 0).astype(np.float64)
    cam = (np.linalg.inv(K) @ pix) * d[None]
    return (c2w[:3, :3] @ cam + c2w[:3, 3:4]).T


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity transform (s, R, t) minimising |s R src + t - dst|."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(S) @ D) / max(var_s, 1e-12))
    t = mu_d - s * R @ mu_s
    return s, R, t


def robust_sim3(src: np.ndarray, dst: np.ndarray, iters: int = 4, keep: float = 0.7):
    sel = np.arange(len(src))
    s, R, t = umeyama(src, dst)
    for _ in range(iters):
        res = np.linalg.norm(s * src @ R.T + t - dst, axis=1)
        cut = np.quantile(res, keep)
        sel = np.flatnonzero(res <= cut)
        if len(sel) < 30:
            break
        s, R, t = umeyama(src[sel], dst[sel])
    res = np.linalg.norm(s * src[sel] @ R.T + t - dst[sel], axis=1)
    return s, R, t, float(np.median(res))


class StreamingMap:
    def __init__(self, engine, res: int, chunk_new: int = 4, overlap: int = 3, anchors: int = 2,
                 stitch_tol: float = 0.08):
        self.engine = engine
        self.stitch_tol = stitch_tol
        self.res = res
        self.chunk_new = chunk_new
        self.overlap = overlap
        self.anchors = anchors
        self.frames: dict[int, Keyframe] = {}
        self.skipped: set[int] = set()
        self.chunks = 0
        self.metric = bool(engine.metric)
        self.T: np.ndarray | None = None          # map frame -> room frame
        self.locked = False
        self.floor_found = False
        self.unit = 1.0
        self.grid = None                           # coverage3d.CoverageGrid
        self.last_status = "ok"
        self.lost_count = 0

    # ------------------------------------------------------------ bookkeeping
    def order(self) -> list[int]:
        return sorted(self.frames)

    def todo(self, paths: list[Path]) -> list[Path]:
        return [p for p in paths if int(p.stem) not in self.frames and int(p.stem) not in self.skipped]

    def latest(self) -> Keyframe | None:
        return self.frames[max(self.frames)] if self.frames else None

    # ------------------------------------------------------------ one chunk
    def step(self, paths: list[Path], lock) -> dict | None:
        todo = self.todo(paths)
        if not todo:
            return None
        t0 = time.time()
        if not self.frames:
            batch = todo[: self.chunk_new + self.overlap]
            rec = self._run(batch, lock)
            for i, p in enumerate(batch):
                self._add(p, rec, i, np.eye(4), 1.0)
            status, resid = "ok", 0.0
            new = batch
        else:
            new = todo[: self.chunk_new]
            shared = self._shared_frames()
            batch = [self.frames[i].path for i in shared] + new
            rec = self._run(batch, lock)
            status, resid, S, s = self._align(rec, shared)
            if status == "ok":
                for j, p in enumerate(new):
                    self._add(p, rec, len(shared) + j, S, s)
                self.lost_count = 0
            else:
                self.skipped.update(int(p.stem) for p in new)
                self.lost_count += 1
        self.chunks += 1
        self.last_status = status
        added = [int(p.stem) for p in new] if status == "ok" else []
        self._update_room(added)
        return {"status": status, "added": added, "residual": round(resid, 4),
                "seconds": round(time.time() - t0, 2), "frames_in_map": len(self.frames),
                "skipped": len(self.skipped)}

    def _run(self, paths: list[Path], lock):
        images = [Image.open(p).convert("RGB") for p in paths]
        with lock:
            return self.engine.run(images, self.res, view_ids=[int(p.stem) for p in paths],
                                   meta=[frame_meta(p) for p in paths])

    def load_all(self, paths: list[Path], rec) -> None:
        """Fill an empty map from one reconstruction of all frames at once (quick scan)."""
        for i, p in enumerate(paths):
            self._add(p, rec, i, np.eye(4), 1.0)
        self.chunks = 1
        self.last_status = "ok"
        self._update_room([int(p.stem) for p in paths])

    def _shared_frames(self) -> list[int]:
        order = self.order()
        recent = order[-self.overlap:]
        anchors = []
        if self.anchors and len(order) > self.overlap + 2:
            last = self.frames[order[-1]].c2w
            f0, p0 = last[:3, 2], last[:3, 3]
            span = self._scene_span()
            scored = []
            for i in order[: -self.overlap - 2]:   # not the frames right before the recent ones
                c = self.frames[i].c2w
                cosang = float(c[:3, 2] @ f0)
                dist = float(np.linalg.norm(c[:3, 3] - p0)) / span
                if cosang > 0.75 and dist < 0.6:
                    scored.append((cosang - dist, i))
            anchors = [i for _, i in sorted(scored, reverse=True)[: self.anchors]]
        return sorted(set(recent + anchors))

    def _scene_span(self) -> float:
        cams = np.array([f.c2w[:3, 3] for f in self.frames.values()])
        med = np.median([np.median(f.depth[f.depth > 0]) for f in list(self.frames.values())[-6:]])
        return max(float(np.ptp(cams, axis=0).max()) if len(cams) > 1 else 0.0, float(med), 1e-6)

    def _align(self, rec, shared: list[int]):
        """Sim(3) from this chunk's frame to the map, using pixels both runs saw in the shared frames."""
        src, dst = [], []
        c2ws_local = np.linalg.inv(np.stack([_hom(e) for e in rec.extrinsics]))
        for j, i in enumerate(shared):
            g = self.frames[i]
            dl, cl, skl, _, Kl = _fit_shape(g.depth.shape, rec.depth[j],
                                           None if rec.conf is None else rec.conf[j],
                                           None if rec.sky is None else rec.sky[j],
                                           rec.images[j], np.asarray(rec.intrinsics[j], np.float64))
            H, W = dl.shape
            ys, xs = np.mgrid[3:H - 3:6, 3:W - 3:6]
            ys, xs = ys.ravel(), xs.ravel()
            ok = (dl[ys, xs] > 0) & np.isfinite(dl[ys, xs]) & (g.depth[ys, xs] > 0)
            if cl is not None:
                ok &= cl[ys, xs] >= np.median(cl)
            if g.conf is not None:
                ok &= g.conf[ys, xs] >= g.conf_cut
            if skl is not None:
                ok &= ~skl[ys, xs]
            if g.sky is not None:
                ok &= ~g.sky[ys, xs]
            ys, xs = ys[ok], xs[ok]
            if len(ys) < 50:
                continue
            src.append(backproject(dl, Kl, c2ws_local[j], ys, xs))
            dst.append(backproject(g.depth, g.K, g.c2w, ys, xs))
        if not src:
            return "lost", 1.0, None, 1.0
        src, dst = np.concatenate(src), np.concatenate(dst)
        s, R, t, med = robust_sim3(src, dst)
        depth_scale = float(np.median(np.linalg.norm(dst - dst.mean(0), axis=1))) or 1.0
        rel = med / depth_scale
        ok = 0.2 < s < 5 and rel < self.stitch_tol
        S = np.eye(4)
        S[:3, :3], S[:3, 3] = R, t
        if not ok:
            log.warning("Chunk rejected: scale %.3f, relative residual %.3f (limit %.2f, WORLDCRAFT_STITCH_TOL)",
                        s, rel, self.stitch_tol)
        else:
            log.info("Chunk stitched: scale %.3f, relative residual %.3f", s, rel)
        return ("ok" if ok else "lost"), rel, S, s

    def _add(self, path: Path, rec, i: int, S: np.ndarray, s: float):
        c2w_l = np.linalg.inv(_hom(rec.extrinsics[i]))
        c2w = np.eye(4)
        c2w[:3, :3] = S[:3, :3] @ c2w_l[:3, :3]
        c2w[:3, 3] = s * S[:3, :3] @ c2w_l[:3, 3] + S[:3, 3]
        depth = rec.depth[i]
        conf = None if rec.conf is None else rec.conf[i].astype(np.float32)
        sky = None if rec.sky is None else rec.sky[i]
        image, K = rec.images[i], np.asarray(rec.intrinsics[i], np.float64)
        if self.frames:
            shape = next(iter(self.frames.values())).depth.shape
            depth, conf, sky, image, K = _fit_shape(shape, depth, conf, sky, image, K)
        kf = Keyframe(
            idx=int(path.stem), path=path, depth=(depth * s).astype(np.float32), conf=conf,
            sky=sky, K=K, c2w=c2w, image=image, chunk=self.chunks,
            conf_cut=float(np.percentile(conf, 30)) if conf is not None else 0.0,
        )
        self.frames[kf.idx] = kf
        self.metric = self.metric or bool(rec.metric)

    # ------------------------------------------------------------ room frame
    def _update_room(self, added: list[int]):
        from .coverage3d import CoverageGrid

        if not self.frames:
            return
        if not self.locked:
            pts, _ = self.points_map(stride=4, max_frames=40)
            if len(pts) < 500:
                return
            order = self.order()
            c2ws = np.stack([self.frames[i].c2w for i in order])
            T, floor_found = room_frame(pts, c2ws)
            changed = self.T is None or not np.allclose(T, self.T, atol=1e-3)
            self.T = T
            self.floor_found = floor_found
            if not self.metric:
                cams = c2ws[:, :3, 3]
                self.unit = max(float(np.median(np.linalg.norm(pts - cams.mean(0), axis=1))) / 2.0, 1e-6)
            if floor_found and len(self.frames) >= 8:
                self.locked = True
            if changed or self.grid is None:
                for f in self.frames.values():
                    f.room_pts = None
                self.grid = CoverageGrid(self.unit)
                for i in order:
                    self.grid.integrate(self.frames[i], self.T)
                return
        for i in added:
            self.grid.integrate(self.frames[i], self.T)

    # ------------------------------------------------------------ outputs
    def points_map(self, stride: int = 2, max_frames: int | None = None):
        """Coloured points in the map frame."""
        order = self.order()
        if max_frames and len(order) > max_frames:
            order = [order[k] for k in np.linspace(0, len(order) - 1, max_frames).round().astype(int)]
        P, C = [], []
        for i in order:
            f = self.frames[i]
            pts, cols = _frame_points(f, stride)
            P.append(pts)
            C.append(cols)
        if not P:
            return np.zeros((0, 3)), np.zeros((0, 3), np.uint8)
        return np.concatenate(P), np.concatenate(C)

    def points_room(self, stride: int = 2, max_points: int = 200_000):
        """Coloured points in the room frame (cached per frame)."""
        P, C = [], []
        for i in self.order():
            f = self.frames[i]
            if f.room_pts is None:
                pts, cols = _frame_points(f, stride)
                f.room_pts = geometry.transform(self.T, pts) if self.T is not None else pts.astype(np.float32)
                f.room_cols = cols
            P.append(f.room_pts)
            C.append(f.room_cols)
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
        pts, cols = np.concatenate(P), np.concatenate(C)
        voxel = 0.012 * (1.0 if self.metric else self.unit)
        pts, cols = geometry.voxel_downsample(pts, cols, voxel)
        if len(pts) > max_points:
            sel = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
            pts, cols = pts[sel], cols[sel]
        return pts, cols

    def as_recon(self):
        """All frames in the map as one Recon (for meshing and export)."""
        from .engine import Recon

        order = self.order()
        fr = [self.frames[i] for i in order]
        conf = None if fr[0].conf is None else np.stack([f.conf for f in fr])
        sky = None if fr[0].sky is None else np.stack([f.sky for f in fr])
        w2c = np.stack([np.linalg.inv(f.c2w)[:3, :] for f in fr])
        return Recon(depth=np.stack([f.depth for f in fr]), conf=conf, sky=sky, extrinsics=w2c,
                     intrinsics=np.stack([f.K for f in fr]), images=np.stack([f.image for f in fr]),
                     metric=self.metric, seconds=0.0)

    def cameras_room(self) -> list[dict]:
        if self.T is None:
            return []
        out = []
        for i in self.order():
            f = self.frames[i]
            m = self.T @ f.c2w
            H = f.depth.shape[0]
            out.append({
                "kf": i,
                "position": [round(float(v), 3) for v in m[:3, 3]],
                "forward": [round(float(v), 4) for v in m[:3, 2]],
                "up": [round(float(v), 4) for v in -m[:3, 1]],
                "fov_y": round(float(np.degrees(2 * np.arctan(H / 2 / f.K[1, 1]))), 2),
                "aspect": round(f.depth.shape[1] / H, 4),
            })
        return out


def frame_meta(path: Path) -> dict | None:
    """Phone sensor data saved next to a keyframe (quick scan): yaw/pitch in degrees, ring, spot."""
    import json

    try:
        return json.loads(path.with_suffix(".json").read_text())
    except (OSError, ValueError):
        return None


def _frame_points(f: Keyframe, stride: int):
    H, W = f.depth.shape
    ys, xs = np.mgrid[0:H:stride, 0:W:stride]
    ys, xs = ys.ravel(), xs.ravel()
    ok = (f.depth[ys, xs] > 0) & np.isfinite(f.depth[ys, xs])
    if f.conf is not None:
        ok &= f.conf[ys, xs] >= f.conf_cut
    if f.sky is not None:
        ok &= ~f.sky[ys, xs]
    ys, xs = ys[ok], xs[ok]
    return backproject(f.depth, f.K, f.c2w, ys, xs).astype(np.float32), f.image[ys, xs]


def room_frame(points: np.ndarray, c2ws: np.ndarray):
    """Map frame -> room frame: floor y = 0, +y up, origin under the first camera, -z = first view."""
    rng = np.random.default_rng(0)
    up = -c2ws[:, :3, 1].mean(axis=0)
    up /= np.linalg.norm(up)
    n, d, found = geometry.find_floor(points, up, rng)
    if found:
        up = n
    else:
        d = float(np.percentile(points @ up, 1))
    fwd = c2ws[0, :3, 2] - (c2ws[0, :3, 2] @ up) * up
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.cross(up, [1.0, 0, 0])
    fwd /= np.linalg.norm(fwd)
    z_axis = -fwd
    x_axis = np.cross(up, z_axis)
    R = np.stack([x_axis, up, z_axis])
    if found:
        # Square the frame up with the walls (the nearest wall direction to where you started),
        # so the top view is a clean rectangle and "outside the room" isn't mistaken for unscanned.
        yaw = geometry._footprint_yaw((points @ R.T)[:, [0, 2]], rng)
        cy, sy = np.cos(yaw), np.sin(yaw)
        R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ R
    o = c2ws[0, :3, 3]
    o_floor = o - ((o @ up) - d) * up
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ o_floor
    return T, bool(found)
