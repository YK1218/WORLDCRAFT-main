"""Synthetic room with exact geometry, rendered in the same format Depth Anything 3 returns.

Used by the mock engine (no GPU needed) and by the tests. The room is 4.2 m wide,
3.4 m deep and 2.6 m high, with a table on legs (and a box on it), a chair, a sofa, a cabinet and a stool.
"""
from __future__ import annotations

import os

import numpy as np

# Depth noise of the simulated "model": per pixel, and a per-view scale error (for robustness tests).
NOISE = float(os.getenv("WORLDCRAFT_MOCK_NOISE", "0.004"))
VIEW_BIAS = float(os.getenv("WORLDCRAFT_MOCK_VIEW_BIAS", "0.0"))
# 1 = someone walking through the room while it is scanned (in a different place in every photo)
PERSON = os.getenv("WORLDCRAFT_MOCK_PERSON", "0") == "1"

ROOM_MIN = np.array([-2.1, 0.0, -1.7])
ROOM_MAX = np.array([2.1, 2.6, 1.7])

# (min corner, max corner, colour)
FURNITURE = [
    (np.array([-0.70, 0.70, -0.40]), np.array([0.70, 0.75, 0.40]), (140, 92, 58)),     # table top
    (np.array([-0.70, 0.00, -0.40]), np.array([-0.64, 0.70, -0.34]), (120, 78, 48)),   # table leg
    (np.array([-0.70, 0.00, 0.34]), np.array([-0.64, 0.70, 0.40]), (120, 78, 48)),   # table leg
    (np.array([0.64, 0.00, -0.40]), np.array([0.70, 0.70, -0.34]), (120, 78, 48)),   # table leg
    (np.array([0.64, 0.00, 0.34]), np.array([0.70, 0.70, 0.40]), (120, 78, 48)),   # table leg
    (np.array([0.95, 0.42, -1.35]), np.array([1.40, 0.47, -0.90]), (186, 152, 52)),    # chair seat
    (np.array([1.36, 0.47, -1.35]), np.array([1.40, 0.95, -0.90]), (186, 152, 52)),    # chair back
    (np.array([0.95, 0.00, -1.35]), np.array([0.99, 0.42, -1.31]), (150, 122, 40)),   # chair leg
    (np.array([0.95, 0.00, -0.94]), np.array([0.99, 0.42, -0.90]), (150, 122, 40)),   # chair leg
    (np.array([1.36, 0.00, -1.35]), np.array([1.40, 0.42, -1.31]), (150, 122, 40)),   # chair leg
    (np.array([1.36, 0.00, -0.94]), np.array([1.40, 0.42, -0.90]), (150, 122, 40)),   # chair leg
    (np.array([-1.00, 0.00, 1.20]), np.array([1.00, 0.85, 1.70]), (64, 92, 150)),      # sofa
    (np.array([1.60, 0.00, -1.30]), np.array([2.10, 1.80, -0.40]), (150, 150, 146)),   # cabinet
    (np.array([0.05, 0.75, -0.25]), np.array([0.40, 0.97, 0.05]), (196, 64, 52)),      # box on the table
    (np.array([-1.65, 0.00, 0.25]), np.array([-1.15, 0.45, 0.75]), (70, 140, 84)),     # stool
]

# Quick-scan standing spots (feet on the floor) and the way you face when the sweep starts.
SPOTS = {
    "middle": (np.array([0.30, 0.0, 0.92]), 0.0),
    "corner": (np.array([-1.80, 0.0, -1.40]), 127.6),   # back in a corner, facing the room's centre
}
EYE_HEIGHT = 1.45
ARM = 0.25   # the phone is held out in front, so it moves on a small circle as you turn


def _look_at(eye, target, world_up=(0.0, 1.0, 0.0)):
    """Camera-to-world rotation in OpenCV convention (x right, y down, z forward)."""
    f = target - eye
    f = f / np.linalg.norm(f)
    r = np.cross(f, world_up)  # right = forward x up  (y-up world)
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)  # down
    return np.stack([r, d, f], axis=1)


def _slab(o, d, lo, hi):
    """Ray/box slab test for many rays. Returns entry t, exit t, entry axis, exit axis."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo[None] - o[None]) / d
        t2 = (hi[None] - o[None]) / d
    tmin = np.minimum(t1, t2)
    tmax = np.maximum(t1, t2)
    enter_axis = np.argmax(tmin, axis=1)
    exit_axis = np.argmin(tmax, axis=1)
    return tmin.max(axis=1), tmax.min(axis=1), enter_axis, exit_axis


def render_views(n_views: int, width: int = 448, height: int = 336, fov_y_deg: float = 55.0, seed: int = 0,
                 angles_deg=None):
    """Render n_views around the room. Returns depth, conf, w2c (N,3,4), K (N,3,3), images (N,H,W,3).

    angles_deg: where each view stands on the walk around the room (0° = first view).
    Defaults to an even sweep."""
    if angles_deg is None:
        span = min(300.0, 30.0 * max(n_views - 1, 1))
        angles = np.radians(-60 + np.linspace(0, span, n_views))
    else:
        angles = np.radians(-60 + np.asarray(angles_deg, dtype=np.float64))
    eyes = [np.array([1.3 * np.sin(a), 1.45, -1.05 * np.cos(a)]) for a in angles]
    targets = [np.array([-0.4 * np.sin(a), 0.75, 0.4 * np.cos(a)]) for a in angles]
    return render_cams(eyes, targets, width, height, fov_y_deg, seed)


def sweep_cams(spot: str, yaws_deg, pitches_deg):
    """Eyes and look-at targets for a quick scan from one spot (yaw: degrees clockwise from
    the direction faced at the start, seen from above; pitch: + is up)."""
    feet, yaw0 = SPOTS.get(spot, SPOTS["middle"])
    eyes, targets = [], []
    for yaw, pitch in zip(yaws_deg, pitches_deg):
        a, p = np.radians(yaw0 + yaw), np.radians(pitch)
        flat = np.array([np.sin(a), 0.0, -np.cos(a)])
        d = np.array([np.cos(p) * np.sin(a), np.sin(p), -np.cos(p) * np.cos(a)])
        eye = feet + np.array([0.0, EYE_HEIGHT, 0.0]) + ARM * flat
        eyes.append(eye)
        targets.append(eye + d)
    return eyes, targets


def render_cams(eyes, targets, width: int = 448, height: int = 336, fov_y_deg: float = 55.0, seed: int = 0):
    """Render one view per (eye, target). Same outputs as render_views."""
    rng = np.random.default_rng(seed)
    fy = (height / 2) / np.tan(np.radians(fov_y_deg) / 2)
    K = np.array([[fy, 0, (width - 1) / 2], [0, fy, (height - 1) / 2], [0, 0, 1]], dtype=np.float64)
    Kinv = np.linalg.inv(K)
    us, vs = np.meshgrid(np.arange(width), np.arange(height))
    pix = np.stack([us, vs, np.ones_like(us)], -1).reshape(-1, 3).T.astype(np.float64)
    rays_cam = Kinv @ pix  # z component is 1, so hit distance t equals camera z-depth
    light = np.array([0.3, 0.9, 0.2])
    light /= np.linalg.norm(light)

    depths, confs, w2cs, Ks, imgs = [], [], [], [], []
    for eye, target in zip(eyes, targets):
        eye = np.asarray(eye, dtype=np.float64)
        R = _look_at(eye, np.asarray(target, dtype=np.float64))
        d = (R @ rays_cam).T  # world ray directions
        n = d.shape[0]

        # Room interior: the ray exits the room box.
        _, t_room, _, ax_room = _slab(eye, d, ROOM_MIN, ROOM_MAX)
        t_best = t_room
        normal = np.zeros((n, 3))
        normal[np.arange(n), ax_room] = -np.sign(d[np.arange(n), ax_room])
        color = np.zeros((n, 3))
        hit = eye[None] + t_room[:, None] * d
        floor = ax_room == 1
        is_floor = floor & (d[:, 1] < 0)
        is_ceiling = floor & (d[:, 1] > 0)
        plank = (np.floor(hit[:, 0] / 0.2) % 2) * 12
        color[:] = (205, 200, 188)
        color[is_floor] = np.stack([150 + plank, 112 + plank * 0.7, 80 + plank * 0.4], -1)[is_floor]
        color[is_ceiling] = (232, 230, 226)

        boxes = list(FURNITURE)
        if PERSON:
            f0 = np.asarray(target, dtype=np.float64) - eye
            k = (np.degrees(np.arctan2(f0[0], -f0[2])) % 90.0) / 90.0
            px, pz = -1.5 + 2.4 * k, -1.0 + 0.4 * np.sin(6.0 * k)
            boxes.append((np.array([px - 0.2, 0.0, pz - 0.15]), np.array([px + 0.2, 1.7, pz + 0.15]), (44, 44, 52)))
        for lo, hi, col in boxes:
            t_in, t_out, ax_in, _ = _slab(eye, d, lo, hi)
            m = (t_in <= t_out) & (t_in > 1e-3) & (t_in < t_best)
            t_best = np.where(m, t_in, t_best)
            nn = np.zeros((n, 3))
            nn[np.arange(n), ax_in] = -np.sign(d[np.arange(n), ax_in])
            normal[m] = nn[m]
            color[m] = col

        shade = 0.45 + 0.55 * np.clip(normal @ light, 0, 1)
        img = np.clip(color * shade[:, None] + rng.normal(0, 3, (n, 3)), 0, 255).astype(np.uint8)
        depth = t_best.reshape(height, width) * (1 + rng.normal(0, NOISE, (height, width)))
        depth = depth * (1 + rng.normal(0, VIEW_BIAS)) if VIEW_BIAS else depth
        conf = 2.0 + rng.random((height, width)) * 3.0

        c2w = np.eye(4)
        c2w[:3, :3] = R
        c2w[:3, 3] = eye
        w2c = np.linalg.inv(c2w)
        depths.append(depth.astype(np.float32))
        confs.append(conf.astype(np.float32))
        w2cs.append(w2c)
        Ks.append(K.astype(np.float32))
        imgs.append(img.reshape(height, width, 3))

    w2cs = np.stack(w2cs)
    # Like DA3, express everything relative to the first camera (its frame is the world).
    c2w0 = np.linalg.inv(w2cs[0])
    w2cs = np.einsum("nij,jk->nik", w2cs, c2w0)
    return (
        np.stack(depths),
        np.stack(confs),
        w2cs[:, :3, :].astype(np.float32),
        np.stack(Ks),
        np.stack(imgs),
    )
