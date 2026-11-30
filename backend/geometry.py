"""Turn a reconstruction into a clean, gravity-aligned room model and export it."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .engine import Recon


def _hom(ext: np.ndarray) -> np.ndarray:
    out = np.tile(np.eye(4), (ext.shape[0], 1, 1))
    out[:, :3, :4] = ext[:, :3, :4]
    return out


def conf_threshold(rec: Recon, conf_percentile: float = 40.0) -> float | None:
    """Adaptive confidence cut-off, same rule as DA3's own exporter."""
    if rec.conf is None:
        return None
    sky = rec.sky
    base = rec.conf[~sky] if sky is not None and (~sky).sum() > 10 else rec.conf
    lo, hi = np.percentile(base, conf_percentile), np.percentile(base, 90)
    return float(min(max(1.05, lo), hi))


def build_points(rec: Recon, conf_percentile: float = 40.0, max_points: int = 1_000_000, seed: int = 0,
                 pixel_stride: int = 1):
    """Unproject every frame's depth into one coloured point cloud (DA3 world frame)."""
    N, H, W = rec.depth.shape
    sky = rec.sky
    conf_thr = conf_threshold(rec, conf_percentile)
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    pix = np.stack([us, vs, np.ones_like(us)], -1).reshape(-1, 3).T.astype(np.float64)
    c2ws = np.linalg.inv(_hom(rec.extrinsics))
    grid_ok = ((vs % pixel_stride == 0) & (us % pixel_stride == 0)).reshape(-1)

    pts, cols = [], []
    for i in range(N):
        d = rec.depth[i]
        valid = np.isfinite(d) & (d > 0)
        if rec.conf is not None:
            valid &= rec.conf[i] >= conf_thr
        if sky is not None:
            valid &= ~sky[i]
        idx = np.flatnonzero(valid.reshape(-1) & grid_ok)
        if idx.size == 0:
            continue
        rays = np.linalg.inv(rec.intrinsics[i]) @ pix[:, idx]
        xc = rays * d.reshape(-1)[idx][None]
        xw = c2ws[i, :3, :3] @ xc + c2ws[i, :3, 3:4]
        pts.append(xw.T.astype(np.float32))
        cols.append(rec.images[i].reshape(-1, 3)[idx])
    if not pts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    pts = np.concatenate(pts)
    cols = np.concatenate(cols)

    # Drop far-flung outliers (sky, windows, mismatches) with a robust box.
    lo = np.percentile(pts, 0.5, axis=0)
    hi = np.percentile(pts, 99.5, axis=0)
    pad = (hi - lo) * 0.05
    keep = np.all((pts >= lo - pad) & (pts <= hi + pad), axis=1)
    pts, cols = pts[keep], cols[keep]

    # Even density: one point per voxel, then cap the count.
    diag = float(np.linalg.norm(hi - lo)) or 1.0
    pts, cols = voxel_downsample(pts, cols, diag / 1800.0)
    if len(pts) > max_points:
        sel = np.random.default_rng(seed).choice(len(pts), max_points, replace=False)
        pts, cols = pts[sel], cols[sel]
    return pts, cols


def voxel_downsample(pts: np.ndarray, cols: np.ndarray, voxel: float):
    if len(pts) == 0 or voxel <= 0:
        return pts, cols
    q = np.floor((pts - pts.min(axis=0)) / voxel).astype(np.int64)
    q -= q.min(axis=0)
    dims = q.max(axis=0) + 1
    key = (q[:, 0] * dims[1] + q[:, 1]) * dims[2] + q[:, 2]
    _, first = np.unique(key, return_index=True)
    return pts[first], cols[first]


def _fit_plane(p: np.ndarray):
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[-1]
    return n, float(n @ c)


def find_floor(pts: np.ndarray, up: np.ndarray, rng: np.random.Generator):
    """RANSAC for the lowest large plane facing roughly `up`. Returns (normal, offset, found)."""
    h = pts @ up
    lo, hi = np.percentile(h, 1), np.percentile(h, 99)
    span = max(hi - lo, 1e-6)
    band = pts[h < lo + 0.22 * span]
    if len(band) > 60_000:
        band = band[rng.choice(len(band), 60_000, replace=False)]
    if len(band) < 200:
        return up, lo, False
    thr = 0.012 * span
    best_n, best_d, best_count = None, None, 0
    for _ in range(250):
        s = band[rng.choice(len(band), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        if n @ up < 0:
            n = -n
        if n @ up < np.cos(np.radians(25)):
            continue
        d = float(n @ s[0])
        count = int(np.count_nonzero(np.abs(band @ n - d) < thr))
        if count > best_count:
            best_n, best_d, best_count = n, d, count
    if best_n is None or best_count < 0.25 * len(band) or best_count < 0.02 * len(pts):
        return up, lo, False
    inl = band[np.abs(band @ best_n - best_d) < thr]
    n, d = _fit_plane(inl)
    if n @ up < 0:
        n, d = -n, -d
    return n, d, True


def align_scene(pts: np.ndarray, extrinsics: np.ndarray, seed: int = 0):
    """Rotate/translate so the floor is y = 0, +y is up and the walls line up with x and z.

    Returns a 4x4 transform from DA3 world to the aligned room frame, plus info.
    """
    rng = np.random.default_rng(seed)
    c2ws = np.linalg.inv(_hom(extrinsics))
    # People hold the camera roughly upright, so the cameras' average "up" (-y in OpenCV) ≈ gravity.
    up = -c2ws[:, :3, 1].mean(axis=0)
    up /= np.linalg.norm(up)
    n, d, found = find_floor(pts, up, rng)
    if found:
        up = n

    # Forward of the first camera, flattened onto the floor plane, becomes -z (viewer default view).
    fwd = c2ws[0, :3, 2]
    fwd = fwd - (fwd @ up) * up
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.cross(up, [1.0, 0, 0])
    fwd /= np.linalg.norm(fwd)
    z_axis = -fwd
    x_axis = np.cross(up, z_axis)
    R = np.stack([x_axis, up, z_axis])  # rows: new axes in old coordinates

    p = pts @ R.T
    floor_y = d if found else float(np.percentile(p[:, 1], 1))

    # Yaw: rotate so the room's footprint rectangle is axis-aligned (closest to the first view).
    yaw = _footprint_yaw(p[:, [0, 2]], rng)
    cy, sy = np.cos(yaw), np.sin(yaw)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    R = Ry @ R
    p = pts @ R.T

    lo = np.percentile(p, 1.5, axis=0)
    hi = np.percentile(p, 98.5, axis=0)
    t = -np.array([(lo[0] + hi[0]) / 2, floor_y, (lo[2] + hi[2]) / 2])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T, {"floor_found": bool(found)}


def _footprint_yaw(xz: np.ndarray, rng: np.random.Generator) -> float:
    try:
        import cv2
    except ImportError:
        return 0.0
    if len(xz) < 50:
        return 0.0
    sub = xz[rng.choice(len(xz), min(len(xz), 30_000), replace=False)]
    lo, hi = np.percentile(sub, 1, axis=0), np.percentile(sub, 99, axis=0)
    sub = sub[np.all((sub >= lo) & (sub <= hi), axis=1)]
    box = cv2.boxPoints(cv2.minAreaRect(sub.astype(np.float32)))
    e = box[1] - box[0]
    theta = np.arctan2(e[1], e[0])
    theta = (theta + np.pi / 4) % (np.pi / 2) - np.pi / 4  # nearest axis
    # align_scene's yaw matrix rotates (x, z) by -yaw, so yaw = theta lays that edge on the x axis.
    return float(theta)


def transform(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return (pts @ T[:3, :3].T + T[:3, 3]).astype(np.float32)


def room_summary(p: np.ndarray, metric: bool, floor_found: bool) -> dict:
    lo = np.percentile(p, 1, axis=0)
    hi = np.percentile(p, 99, axis=0)
    return {
        "width": round(float(hi[0] - lo[0]), 3),
        "depth": round(float(hi[2] - lo[2]), 3),
        "height": round(float(np.percentile(p[:, 1], 99.5)), 3),
        "units": "m" if metric else "relative",
        "floor_found": floor_found,
        "bounds": {"min": [round(float(v), 3) for v in p.min(axis=0)], "max": [round(float(v), 3) for v in p.max(axis=0)]},
    }


def camera_list(rec: Recon, T: np.ndarray) -> list[dict]:
    c2ws = np.linalg.inv(_hom(rec.extrinsics))
    N, H, W = rec.depth.shape
    cams = []
    for i in range(N):
        m = T @ c2ws[i]
        fy = float(rec.intrinsics[i][1, 1])
        cams.append({
            "position": [round(float(v), 4) for v in m[:3, 3]],
            "forward": [round(float(v), 4) for v in m[:3, 2]],
            "up": [round(float(v), 4) for v in -m[:3, 1]],
            "fov_y": round(float(np.degrees(2 * np.arctan(H / 2 / fy))), 2),
            "aspect": round(W / H, 4),
        })
    return cams


def write_ply(path: Path, pts: np.ndarray, cols: np.ndarray) -> None:
    n = len(pts)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    arr = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr["x"], arr["y"], arr["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    arr["r"], arr["g"], arr["b"] = cols[:, 0], cols[:, 1], cols[:, 2]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())
    tmp.replace(path)


def write_glb(path: Path, pts: np.ndarray, cols: np.ndarray, cams: list[dict]) -> None:
    """Point cloud + camera frustums as a .glb (opens in Blender, three.js, gltf viewers)."""
    import trimesh

    scene = trimesh.Scene()
    rgba = np.concatenate([cols, np.full((len(cols), 1), 255, np.uint8)], axis=1)
    scene.add_geometry(trimesh.PointCloud(vertices=pts, colors=rgba), node_name="room_points")
    if cams:
        size = 0.12
        segs = []
        for c in cams:
            o = np.array(c["position"])
            f = np.array(c["forward"])
            u = np.array(c["up"])
            r = np.cross(f, u)
            hh = np.tan(np.radians(c["fov_y"]) / 2) * size
            hw = hh * c["aspect"]
            corners = [o + f * size + r * sx * hw + u * sy * hh for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for k in range(4):
                segs.append([o, corners[k]])
                segs.append([corners[k], corners[(k + 1) % 4]])
        path3d = trimesh.load_path(np.array(segs))
        scene.add_geometry(path3d, node_name="cameras")
    tmp = path.with_suffix(".tmp.glb")
    scene.export(str(tmp))
    tmp.replace(path)


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)
