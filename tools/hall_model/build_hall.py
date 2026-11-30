"""Build the hall as a WorldCraft scan from the 49 hall photos.

The room is modelled by hand in the app's room frame (metres, y up, floor y = 0, -z = the clock
wall, which is where the earlier quick scan of this room started), with every surface coloured
from the photos (perspective-corrected), and written in exactly the format the app's own build
writes: scene.json + room_static.glb + objects/obj_NN.glb + blockout.glb + segmented.glb.
The app's own backend modules write blockout/segmented and compute relationships, so moving,
turning, undo and the placement rules work unchanged.

usage: python build_hall.py <app_dir> <photos_order.txt> <out_scan_dir>
"""
from __future__ import annotations

import copy
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import trimesh

APP = Path(sys.argv[1])
ORDER = Path(sys.argv[2])
OUT = Path(sys.argv[3])
sys.path.insert(0, str(APP))
sys.path.insert(0, str(Path(__file__).parent))
from backend import objects as objmod, primitives, scene_edit  # noqa: E402
from quads import QUADS, SAMPLES  # noqa: E402

PHOTOS = ORDER.read_text().split("\n")
_cache: dict[int, np.ndarray] = {}


def photo(i: int) -> np.ndarray:
    if i not in _cache:
        im = cv2.imread(PHOTOS[i], cv2.IMREAD_COLOR)
        _cache[i] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return _cache[i]


def rectify(key: str, w: int, h: int, mask_poly=None) -> np.ndarray:
    i, q = QUADS[key]
    src = photo(i)
    if mask_poly is not None:   # paint out what stands in front of the surface
        m = np.zeros(src.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.array(mask_poly, np.int32)], 255)
        src = cv2.inpaint(src, m, 9, cv2.INPAINT_TELEA)
    M = cv2.getPerspectiveTransform(np.float32(q), np.float32([(0, 0), (w, 0), (w, h), (0, h)]))
    return cv2.warpPerspective(src, M, (w, h), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def sample(key: str) -> np.ndarray:
    i, x0, y0, x1, y1 = SAMPLES[key]
    return np.median(photo(i)[y0:y1, x0:x1].reshape(-1, 3), axis=0)


def hexof(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*[int(np.clip(c, 0, 255)) for c in rgb])


def rgb(hexs: str) -> np.ndarray:
    return np.array([int(hexs[k:k + 2], 16) for k in (1, 3, 5)], float)


C = {k: sample(k) for k in SAMPLES}
C["pipe"] = rgb("#8b2b25")
C["chair"] = rgb("#151515")
C["wardrobe"] = C["wardrobe"] * 1.05
LIGHT = np.array([0.35, 1.0, 0.55]) / np.linalg.norm([0.35, 1.0, 0.55])


# ------------------------------------------------------------------ mesh building

class MB:
    """Collects vertex-coloured geometry (the format the viewer's loadMesh draws, unlit)."""

    def __init__(self):
        self.V, self.F, self.C = [], [], []
        self.n = 0

    def add(self, V, F, Cols):
        self.V.append(np.asarray(V, np.float64))
        self.F.append(np.asarray(F, np.int64) + self.n)
        self.C.append(np.clip(np.asarray(Cols, float), 0, 255))
        self.n += len(V)

    def grid(self, origin, u, v, tex=None, color=None, res=0.05, shade=True, flat=0.0, ao=None):
        """A rectangle origin + s*u + t*v (s, t in [0, 1]); seen from the front, u points right and
        v points down. Coloured by `tex` (image: s -> columns, t -> rows) or a flat colour."""
        origin, u, v = (np.asarray(a, float) for a in (origin, u, v))
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        nu = int(np.clip(math.ceil(lu / res), 1, 260))
        nv = int(np.clip(math.ceil(lv / res), 1, 260))
        s, t = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        P = origin + s[..., None] * u + t[..., None] * v
        if tex is not None:
            cols = cv2.resize(tex, (nu + 1, nv + 1), interpolation=cv2.INTER_AREA).astype(float)
        else:
            cols = np.broadcast_to(np.asarray(color, float), (nv + 1, nu + 1, 3)).copy()
        normal = np.cross(v, u)
        normal /= np.linalg.norm(normal)
        if shade:
            k = (0.80 + 0.20 * max(0.0, float(normal @ LIGHT))) if tex is None else (0.92 + 0.08 * max(0.0, float(normal @ LIGHT)))
            cols *= k + flat
        if ao is not None:
            cols *= ao(P)[..., None]
        idx = np.arange((nu + 1) * (nv + 1)).reshape(nv + 1, nu + 1)
        a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
        # winding so the face points along cross(v, u) (towards the viewer)
        F = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
        self.add(P.reshape(-1, 3), F, cols.reshape(-1, 3))

    def box(self, c, size, faces=None, res=0.05, default=(128, 128, 128), shade=True):
        """Axis-aligned box. faces: {'+x': tex-or-colour, ...}; textures are seen from outside,
        top ('+y') has image-up towards -z."""
        c = np.asarray(c, float)
        hx, hy, hz = np.asarray(size, float) / 2
        faces = faces or {}
        spec = {
            "+z": ([c[0] - hx, c[1] + hy, c[2] + hz], [2 * hx, 0, 0], [0, -2 * hy, 0]),
            "-z": ([c[0] + hx, c[1] + hy, c[2] - hz], [-2 * hx, 0, 0], [0, -2 * hy, 0]),
            "+x": ([c[0] + hx, c[1] + hy, c[2] + hz], [0, 0, -2 * hz], [0, -2 * hy, 0]),
            "-x": ([c[0] - hx, c[1] + hy, c[2] - hz], [0, 0, 2 * hz], [0, -2 * hy, 0]),
            "+y": ([c[0] - hx, c[1] + hy, c[2] - hz], [2 * hx, 0, 0], [0, 0, 2 * hz]),
            "-y": ([c[0] - hx, c[1] - hy, c[2] + hz], [2 * hx, 0, 0], [0, 0, -2 * hz]),
        }
        for k, (o, u, v) in spec.items():
            f = faces.get(k, default)
            if isinstance(f, np.ndarray) and f.ndim == 3:
                self.grid(o, u, v, tex=f, res=min(res, 0.012), shade=shade)
            else:
                self.grid(o, u, v, color=f, res=res, shade=shade)

    def cylinder(self, base, radius, height, color, axis="y", sections=24, shade=True):
        m = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
        if axis == "y":
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
            m.apply_translation([0, height / 2, 0])
        elif axis == "x":
            m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
            m.apply_translation([height / 2, 0, 0])
        else:
            m.apply_translation([0, 0, height / 2])
        m.apply_translation(base)
        self.mesh(m, color, shade)

    def mesh(self, m, color, shade=True):
        cols = np.tile(np.asarray(color, float), (len(m.vertices), 1))
        if shade:
            nrm = m.vertex_normals
            cols *= (0.75 + 0.25 * np.clip(nrm @ LIGHT, 0, 1))[:, None]
        self.add(m.vertices, m.faces, cols)

    def trimesh(self, origin=(0, 0, 0)):
        V = np.concatenate(self.V) - np.asarray(origin, float)
        F = np.concatenate(self.F)
        Cc = np.concatenate(self.C)
        rgba = np.column_stack([np.clip(Cc, 0, 255), np.full(len(Cc), 255)]).astype(np.uint8)
        return trimesh.Trimesh(vertices=V.astype(np.float32), faces=F, vertex_colors=rgba, process=False)


def noise(h, w, amp=6, seed=0, blur=3):
    r = np.random.default_rng(seed).normal(0, amp, (h, w, 1)).astype(np.float32)
    if blur:
        r = cv2.GaussianBlur(r, (0, 0), blur)[..., None]
    return r


def plain(col, h, w, amp=5, seed=0):
    return np.clip(np.asarray(col, np.float32)[None, None] + noise(h, w, amp, seed), 0, 255)


def tile_tex(key_or_img, w, h):
    img = key_or_img
    reps = (math.ceil(h / img.shape[0]), math.ceil(w / img.shape[1]), 1)
    return np.tile(img, reps)[:h, :w]


# ------------------------------------------------------------------ the room

X0, X1, Z0, Z1, H = -1.45, 1.25, -1.70, 1.80, 2.68
DOOR = (0.86, 1.76, 2.05)          # east wall: z from, z to, height
OPEN = (-1.05, -0.20, 2.05)        # south wall opening to the passage: x from, x to, height
NICHE = (-0.35, 0.95, 2.05, 0.30)  # west wall niche: z from, z to, height, depth
PASS_END = 3.55


def wall_ao(P):
    """Soft darkening into corners, at the floor and towards the ceiling (baked light)."""
    dx = np.minimum(P[..., 0] - X0, X1 - P[..., 0])
    dz = np.minimum(P[..., 2] - Z0, Z1 - P[..., 2])
    d_corner = np.minimum(np.where(dx < 0.02, 9, dx), np.where(dz < 0.02, 9, dz))
    f = 1 - 0.18 * np.exp(-np.clip(d_corner, 0, 9) / 0.18)
    f *= 1 - 0.20 * np.exp(-P[..., 1] / 0.10)
    f *= 1 - 0.10 * np.exp(-(H - P[..., 1]) / 0.15)
    return f


def floor_ao(P):
    dx = np.minimum(P[..., 0] - X0, X1 - P[..., 0])
    dz = np.minimum(P[..., 2] - Z0, Z1 - P[..., 2])
    return 1 - 0.22 * np.exp(-np.clip(np.minimum(dx, dz), 0, 9) / 0.12)


def wall_rects(mb, u_axis, fixed, lo, hi, holes, inward, color):
    """A wall split around rectangular holes. u_axis 0 (runs along x) or 2 (along z)."""
    cuts = sorted({lo, hi, *[h[0] for h in holes], *[h[1] for h in holes]})
    for a, b in zip(cuts[:-1], cuts[1:]):
        top_of_hole = next((h[2] for h in holes if h[0] <= a and b <= h[1]), None)
        spans = [(0.0, H)] if top_of_hole is None else [(top_of_hole, H)]
        for y0, y1 in spans:
            p = lambda s, y: [s, y, fixed] if u_axis == 0 else [fixed, y, s]  # noqa: E731
            # face points inward: choose direction of u so that cross(v, u) = inward
            if (u_axis == 0 and inward[2] > 0) or (u_axis == 2 and inward[0] < 0):
                o, u = p(a, y1), np.subtract(p(b, y1), p(a, y1))
            else:
                o, u = p(b, y1), np.subtract(p(a, y1), p(b, y1))
            mb.grid(o, u, [0, -(y1 - y0), 0], color=color, res=0.05, ao=wall_ao)


def floor_tiles(mb, x0, x1, z0, z1, ao=floor_ao, seed=1):
    rng = np.random.default_rng(seed)
    T, g = 0.60, 0.004
    mb.grid([x0, 0.0, z0], [x1 - x0, 0, 0], [0, 0, z1 - z0], color=C["floor"] * 0.72, res=0.3, shade=False)
    for xa in np.arange(X0 - 0.10, x1, T):
        for za in np.arange(Z0 - 0.25, z1, T):
            a0, a1 = max(xa + g, x0), min(xa + T - g, x1)
            b0, b1 = max(za + g, z0), min(za + T - g, z1)
            if a1 - a0 < 0.005 or b1 - b0 < 0.005:
                continue
            col = C["floor"] * (1 + rng.normal(0, 0.025))
            mb.grid([a0, 0.002, b0], [a1 - a0, 0, 0], [0, 0, b1 - b0], color=col, res=0.06, ao=ao, shade=False)


def build_room() -> trimesh.Trimesh:
    mb = MB()
    wall = C["wall"]
    floor_tiles(mb, X0, X1, Z0, Z1)
    # ceiling (faces down)
    mb.grid([X0, H, Z1], [X1 - X0, 0, 0], [0, 0, -(Z1 - Z0)], color=C["ceiling"], res=0.1, shade=False,
            ao=lambda P: 1 - 0.12 * np.exp(-np.minimum(np.minimum(P[..., 0] - X0, X1 - P[..., 0]),
                                                       np.minimum(P[..., 2] - Z0, Z1 - P[..., 2])) / 0.25))
    # walls with their openings
    wall_rects(mb, 0, Z0, X0, X1, [], (0, 0, 1), wall)                                     # north (clock)
    wall_rects(mb, 2, X1, Z0, Z1, [(DOOR[0], DOOR[1], DOOR[2])], (-1, 0, 0), wall)          # east (door)
    wall_rects(mb, 0, Z1, X0, X1, [(OPEN[0], OPEN[1], OPEN[2])], (0, 0, -1), wall)          # south (passage)
    wall_rects(mb, 2, X0, Z0, Z1, [(NICHE[0], NICHE[1], NICHE[2])], (1, 0, 0), wall)        # west (niche)

    # entrance door: leaf textured from the photo (the rack in front of it painted out), dark frame
    dz0, dz1, dh = DOOR
    door = rectify("door", 360, 820, mask_poly=[(592, 690), (900, 690), (900, 1600), (520, 1600), (520, 1390), (592, 1390)])
    mb.grid([X1 + 0.03, dh, dz0], [0, 0, dz1 - dz0], [0, -dh, 0], tex=door, res=0.01)
    for (a, b, y0, y1) in ((dz0 - 0.05, dz0, 0, dh + 0.05), (dz1, dz1 + 0.04, 0, dh + 0.05), (dz0 - 0.05, dz1 + 0.04, dh, dh + 0.05)):
        mb.box([X1 - 0.005, (y0 + y1) / 2, (a + b) / 2], [0.03, y1 - y0, b - a], default=rgb("#1b1716"), res=0.05)
    # door jamb (the wall's thickness inside the opening)
    for z in (dz0, dz1):
        mb.grid([X1, dh, z], [0.04, 0, 0], [0, -dh, 0], color=wall * 0.85, res=0.1)

    # passage behind the south opening: side walls, floor, ceiling, loft slab, far door, mat
    ox0, ox1, oh = OPEN
    floor_tiles(mb, ox0, ox1, Z1, PASS_END, ao=lambda P: np.ones(P.shape[:-1]) * 0.9, seed=4)
    mb.grid([ox0, H, PASS_END], [ox1 - ox0, 0, 0], [0, 0, -(PASS_END - Z1)], color=C["ceiling"] * 0.85, res=0.2, shade=False)
    mb.grid([ox1, H, Z1], [0, 0, PASS_END - Z1], [0, -H, 0], color=wall * 0.88, res=0.05)        # east side of passage
    mb.grid([ox0, H, PASS_END], [0, 0, -(PASS_END - Z1)], [0, -H, 0], color=wall * 0.80, res=0.05)  # west side
    end = PASS_END
    fd = rectify("far_door", 240, 640)
    fx0, fx1 = (ox0 + ox1) / 2 - 0.38, (ox0 + ox1) / 2 + 0.38
    mb.grid([ox1, H, end], [-(ox1 - ox0), 0, 0], [0, -H, 0], color=wall * 0.82, res=0.05)
    mb.grid([fx1, 1.97, end - 0.01], [-(fx1 - fx0), 0, 0], [0, -1.97, 0], tex=fd, res=0.012)
    mb.box([(ox0 + ox1) / 2, 2.085, Z1 + 0.30], [ox1 - ox0, 0.07, 0.60], default=wall * 0.9)       # loft slab
    mb.grid([ox0 + 0.12, 0.004, end - 0.45], [0.58, 0, 0], [0, 0, 0.40], tex=rectify("mat", 260, 180)[::-1, ::-1].copy(), res=0.012)
    # wall thickness at the opening (jambs)
    for x in (ox0, ox1):
        mb.grid([x, oh, Z1 - 0.0], [0, 0, 0.12], [0, -oh, 0], color=wall * 0.86, res=0.1)

    # niche in the west wall: back, sides, loft underside; shirts on a rod
    nz0, nz1, nh, nd = NICHE
    xb = X0 - nd
    mb.grid([xb, nh, nz1], [0, 0, -(nz1 - nz0)], [0, -nh, 0], color=wall * 0.9, res=0.05)
    mb.grid([X0, nh, nz0], [-nd, 0, 0], [0, -nh, 0], color=wall * 0.85, res=0.05)
    mb.grid([xb, nh, nz1], [nd, 0, 0], [0, -nh, 0], color=wall * 0.85, res=0.05)
    mb.grid([xb, nh, nz0], [0, 0, nz1 - nz0], [nd, 0, 0], color=wall * 0.75, res=0.05)
    floor_tiles(mb, xb, X0, nz0, nz1, ao=lambda P: np.ones(P.shape[:-1]) * 0.85, seed=7)
    mb.cylinder([xb + 0.15, 1.97, nz0], 0.012, nz1 - nz0, rgb("#5d5d60"), axis="z")
    shirts = rectify("shirts", 300, 620)
    mb.grid([xb + 0.15, 1.95, nz0 + 1.00], [0, 0, -0.95], [0, -0.92, 0], tex=shirts, res=0.01)

    # jeans hanging on the rod across the opening
    mb.cylinder([ox0 - 0.05, 2.02, Z1 - 0.04], 0.012, (ox1 - ox0) + 0.10, rgb("#6a6a6e"), axis="x")
    jeans = rectify("jeans", 300, 760)
    mb.grid([ox0 + 0.63, 2.00, Z1 - 0.05], [-0.58, 0, 0], [0, -1.10, 0], tex=jeans, res=0.01)

    # clock on the north wall (round, from the photo)
    clock = rectify("clock", 256, 256)
    cx, cy, r = 0.42, 1.93, 0.16
    ring, seg = 40, 96
    rr, aa = np.meshgrid(np.linspace(0, 1, ring + 1), np.linspace(0, 2 * np.pi, seg + 1))
    Px = cx + r * rr * np.cos(aa)
    Py = cy + r * rr * np.sin(aa)
    P = np.stack([Px, Py, np.full_like(Px, Z0 + 0.035)], -1)
    u = np.clip(((rr * np.cos(aa)) * 0.5 + 0.5) * 255, 0, 255).astype(int)
    v = np.clip((-(rr * np.sin(aa)) * 0.5 + 0.5) * 255, 0, 255).astype(int)
    cols = clock[v, u].astype(float)
    idx = np.arange((seg + 1) * (ring + 1)).reshape(seg + 1, ring + 1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    mb.add(P.reshape(-1, 3), np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)]),
           cols.reshape(-1, 3))
    mb.cylinder([cx, cy, Z0], r + 0.008, 0.033, rgb("#b9bcbf"), axis="z", sections=48)

    # east wall fixtures: bulb, wind chime, panel, switchboard, door-chain
    mb.cylinder([X1 - 0.04, 2.18, -0.50], 0.05, 0.04, rgb("#e9e6df"), axis="x")
    mb.mesh(trimesh.creation.icosphere(2, 0.045).apply_translation([X1 - 0.10, 2.14, -0.50]), rgb("#f2efe9"))
    sw = rectify("switch", 200, 72)
    mb.grid([X1 - 0.012, 1.32, 0.18], [0, 0, 0.27], [0, -0.10, 0], tex=sw[:, :].copy(), res=0.006)
    pn = rectify("panel", 120, 170)
    mb.grid([X1 - 0.025, 2.05, 0.38], [0, 0, 0.15], [0, -0.21, 0], tex=pn, res=0.006)
    mb.box([X1 - 0.012, 1.945, 0.455], [0.024, 0.21, 0.15], default=rgb("#e8e6e2"))
    mb.cylinder([0.98, 2.38, -0.08], 0.004, H - 2.38 - 0.18, rgb("#cfcfcf"))
    mb.cylinder([0.98, 2.33, -0.08], 0.075, 0.03, rgb("#a8452f"))
    for k in range(6):
        ang = k * math.pi / 3
        mb.cylinder([0.98 + 0.05 * math.cos(ang), 2.02 + 0.03 * (k % 2), -0.08 + 0.05 * math.sin(ang)], 0.009, 0.30, rgb("#1e2a2a"))
    mb.mesh(trimesh.creation.cone(0.05, 0.06).apply_translation([0.98, 1.78, -0.08]), rgb("#c8352d"))

    # red pipe along the top of the south and east walls
    y = 2.47
    mb.cylinder([X0, y, Z1 - 0.07], 0.028, X1 - X0 - 0.07, C["pipe"], axis="x")
    mb.cylinder([X1 - 0.07, y, Z0], 0.028, Z1 - Z0, C["pipe"], axis="z")

    # tube light + wall-mounted Wi-Fi router above the wardrobe (west wall)
    mb.box([X0 + 0.04, 2.27, -0.78], [0.04, 0.035, 1.20], default=rgb("#fffbe8"), shade=False)
    mb.cylinder([X0 + 0.01, 2.36, -0.40], 0.05, 0.03, rgb("#e5e3de"), axis="x")
    mb.box([X0 + 0.04, 2.12, -0.52], [0.05, 0.14, 0.22], default=rgb("#eeeeec"))
    for dzz in (-0.08, 0.08):
        mb.box([X0 + 0.06, 2.00, -0.52 + dzz], [0.012, 0.13, 0.012], default=rgb("#e2e2e2"))

    # ceiling fan
    fx, fz = -0.08, 0.05
    mb.cylinder([fx, 2.30, fz], 0.016, H - 2.30, rgb("#6e655c"))
    mb.cylinder([fx, 2.22, fz], 0.11, 0.09, rgb("#5a524b"))
    for k in range(3):
        ang = k * 2 * math.pi / 3
        blade = trimesh.creation.box(extents=[0.62, 0.012, 0.11])
        blade.apply_translation([0.40, 0, 0])
        blade.apply_transform(trimesh.transformations.rotation_matrix(ang, [0, 1, 0]))
        blade.apply_translation([fx, 2.25, fz])
        mb.mesh(blade, rgb("#3c3632"))
    return mb.trimesh()


# ------------------------------------------------------------------ furniture

def wardrobe_front(w_px=460, h_px=990):
    """Two steel doors: colour from the photo, the seam, lock, the Batman sticker from the photo."""
    t = plain(C["wardrobe"], h_px, w_px, amp=4, seed=3)
    t[:, w_px // 2 - 2:w_px // 2 + 2] *= 0.55
    t[:6], t[-6:], t[:, :6], t[:, -6:] = t[:6] * 0.7, t[-6:] * 0.7, t[:, :6] * 0.7, t[:, -6:] * 0.7
    t[480:520, w_px // 2 + 10:w_px // 2 + 18] = (170, 170, 172)
    t[430:445, w_px // 2 + 8:w_px // 2 + 20] = (120, 120, 122)
    bat = cv2.resize(rectify("batman", 85, 155), (44, 80))
    t[230:310, 120:164] = bat
    return t


def furniture():
    """Every movable thing: geometry (photo-coloured), simple shapes and its box."""
    items = []

    def add(oid, label, hint, x0, x1, z0, z1, y0, y1, color, prims, mesh_fn, crop, form="box"):
        items.append(dict(id=oid, label=label, hint=hint, box=(x0, x1, z0, z1, y0, y1), color=hexof(color),
                          prims=prims, mesh=mesh_fn, crop=crop, form=form))

    # 1 bookshelf (NW corner, against the clock wall, faces +z)
    def m_shelf(mb, c):
        mb.box(c(0, 0.975, 0), [0.60, 1.95, 0.38], {"+z": rectify("shelf", 300, 960)}, default=C["shelf"] * 0.8)
    add("obj_01", "bookshelf", "tall (cabinet, shelf, wardrobe, fridge…)", -1.43, -0.83, -1.69, -1.31, 0, 1.95,
        C["shelf"], [("box", "body", [0, 0.975, 0], [0.60, 1.95, 0.38], C["shelf"])], m_shelf, (4, 0, 280, 480, 1220))

    # 2 bed (along the clock wall)
    def m_bed(mb, c):
        head = rectify("bed_head", 620, 420)
        foot = rectify("bed_foot", 460, 420)
        top = np.concatenate([head[:, :560], foot[:, 40:]], axis=1).astype(np.float32)
        top = cv2.resize(top, (960, 450))
        side = tile_tex(photo(1)[1450:1600, 400:900], 960, 110)
        side_t = np.concatenate([side, plain(rgb("#211c22"), 130, 960, 3)], axis=0)
        mb.box(c(0, 0.24, 0), [1.92, 0.48, 0.90], {"+y": top, "+z": side_t,
               "+x": cv2.resize(side_t, (450, 240)), "-x": cv2.resize(side_t, (450, 240))}, default=rgb("#2a2428"))
    add("obj_02", "bed", "seat-height surface (chair, sofa, bed, stool…)", -0.80, 1.12, -1.69, -0.79, 0, 0.48,
        C["bedsheet"], [("box", "frame", [0, 0.13, 0], [1.92, 0.26, 0.90], rgb("#2a2428")),
                        ("box", "mattress", [0, 0.37, 0], [1.92, 0.22, 0.90], C["bedsheet"])], m_bed, (1, 0, 1100, 900, 1600))

    # 3 side table with red-striped cloth (east wall)
    def m_table(mb, c):
        top = rectify("table_top", 640, 480)
        # image: left = north (-z), top = far edge (east wall, +x) -> on the +y face (+x right, -z up)
        top_r = cv2.rotate(top, cv2.ROTATE_90_CLOCKWISE)                 # rows = z (north->south), cols = x
        cloth = tile_tex(photo(7)[1330:1600, 355:440], 640, 260)
        mb.box(c(0, 0.74, 0), [0.85, 0.04, 0.64], {"+y": top_r}, default=C["tablecloth"])
        for f, (o, sz) in {"-x": ((-0.425, 0.52, 0), (0.01, 0.40, 0.64)), "+z": ((0, 0.52, 0.32), (0.85, 0.40, 0.01)),
                           "-z": ((0, 0.52, -0.32), (0.85, 0.40, 0.01))}.items():
            mb.box(c(*o), sz, {f: cloth}, default=C["tablecloth"] * 0.8)
        for sx in (-1, 1):
            for sz_ in (-1, 1):
                mb.box(c(sx * 0.38, 0.16, sz_ * 0.28), [0.04, 0.32, 0.04], default=rgb("#4b3428"))
    add("obj_03", "side table", "flat top at 0.76 (table, desk, counter…)", 0.38, 1.23, -0.70, -0.06, 0, 0.76,
        C["tablecloth"], [("box", "top", [0, 0.74, 0], [0.85, 0.04, 0.64], C["tablecloth"]),
                          *[("box", "leg", [sx * 0.39, 0.36, sz * 0.29], [0.04, 0.72, 0.04], rgb("#4b3428"))
                            for sx in (-1, 1) for sz in (-1, 1)]], m_table, (6, 0, 900, 800, 1440), form="table")

    # 4 kettle on the table
    def m_kettle(mb, c):
        mb.cylinder(c(0, 0, 0), 0.085, 0.20, rgb("#e7e5df"))
        mb.cylinder(c(0, 0.20, 0), 0.06, 0.03, rgb("#d9d6cf"))
        mb.box(c(0.0, 0.12, 0.10), [0.03, 0.13, 0.03], default=rgb("#e0ddd6"))
    add("obj_04", "kettle", "small item", 0.96, 1.15, -0.29, -0.09, 0.76, 0.99, rgb("#e7e5df"),
        [("cylinder", "body", [0, 0.115, 0], [0.17, 0.23, 0.17], rgb("#e7e5df"))], m_kettle, (6, 680, 960, 800, 1240), form="round")

    # 5 red chowki (low stool) in front of the table
    def m_stool(mb, c):
        top = rectify("stool_top", 480, 420)
        top = cv2.rotate(top, cv2.ROTATE_90_CLOCKWISE)
        mb.box(c(0, 0.415, 0), [0.46, 0.03, 0.46], {"+y": top}, default=C["stool"] * 0.85)
        for sx in (-1, 1):
            for sz_ in (-1, 1):
                mb.box(c(sx * 0.2, 0.20, sz_ * 0.2), [0.04, 0.40, 0.04], default=C["stool"] * 0.7)
    add("obj_05", "red chowki (stool)", "seat-height surface (chair, sofa, bed, stool…)", -0.12, 0.34, -0.62, -0.16, 0, 0.43,
        C["stool"], [("box", "top", [0, 0.415, 0], [0.46, 0.03, 0.46], C["stool"]),
                     *[("box", "leg", [sx * 0.2, 0.20, sz * 0.2], [0.04, 0.40, 0.04], C["stool"] * 0.8)
                       for sx in (-1, 1) for sz in (-1, 1)]], m_stool, (6, 0, 1330, 700, 1600), form="table")

    # 6 plastic 3-drawer unit (east wall, under the switchboard)
    def m_pd(mb, c):
        front = rectify("pdrawer", 260, 300)
        topt = cv2.rotate(rectify("pdrawer_top", 260, 200), cv2.ROTATE_90_CLOCKWISE)
        mb.box(c(0, 0.36, 0), [0.41, 0.72, 0.44], {"-x": front, "+y": topt}, default=C["pdrawer"] * 0.9)
    add("obj_06", "plastic drawers", "seat-height surface (chair, sofa, bed, stool…)", 0.82, 1.23, -0.02, 0.42, 0, 0.72,
        C["pdrawer"], [("box", "body", [0, 0.36, 0], [0.41, 0.72, 0.44], C["pdrawer"])], m_pd, (7, 430, 1120, 730, 1600))

    # 7 water jar
    def m_jar(mb, c):
        mb.cylinder(c(0, 0, 0), 0.13, 0.36, C["jar"] * 1.1)
        mb.cylinder(c(0, 0.36, 0), 0.06, 0.05, C["jar"])
        mb.cylinder(c(0, 0.41, 0), 0.03, 0.04, rgb("#2d6f8a"))
    add("obj_07", "water jar", "small item", 0.94, 1.20, 0.52, 0.78, 0, 0.45, C["jar"],
        [("cylinder", "body", [0, 0.225, 0], [0.26, 0.45, 0.26], C["jar"])], m_jar, (7, 690, 1460, 900, 1600), form="round")

    # 8 metal rack (south-east corner)
    def m_rack(mb, c):
        mb.box(c(0, 0.50, 0), [0.51, 1.00, 0.34], {"-z": rectify("rack", 260, 500)}, default=C["rack"] * 0.9)
    add("obj_08", "rack", "tall (cabinet, shelf, wardrobe, fridge…)", 0.72, 1.23, 1.44, 1.78, 0, 1.00, C["rack"],
        [("box", "body", [0, 0.50, 0], [0.51, 1.00, 0.34], C["rack"])], m_rack, (14, 170, 900, 520, 1560))

    # 9 printer on the rack
    def m_printer(mb, c):
        mb.box(c(0, 0.12, 0), [0.42, 0.24, 0.30], {"-z": rectify("printer", 300, 200)}, default=C["printer"])
        mb.box(c(0, 0.245, 0.02), [0.40, 0.012, 0.26], default=rgb("#55524d"))
    add("obj_09", "printer", "small item", 0.76, 1.18, 1.46, 1.76, 1.00, 1.25, C["printer"],
        [("box", "body", [0, 0.125, 0], [0.42, 0.25, 0.30], C["printer"])], m_printer, (14, 170, 660, 480, 960))

    # 10 suitcase in front of the rack
    def m_case(mb, c):
        mb.box(c(0, 0.32, 0), [0.42, 0.64, 0.26], {"-z": rectify("suitcase", 220, 200)}, default=C["suitcase"])
        mb.box(c(0, 0.68, 0), [0.20, 0.08, 0.03], default=rgb("#202022"))
    add("obj_10", "suitcase", "object", 0.78, 1.20, 1.14, 1.40, 0, 0.72, C["suitcase"],
        [("box", "body", [0, 0.32, 0], [0.42, 0.64, 0.26], C["suitcase"]),
         ("box", "handle", [0, 0.68, 0], [0.20, 0.08, 0.03], C["suitcase"])], m_case, (11, 520, 1380, 780, 1600))

    # 11 black drawer cabinet (south wall)
    def m_cab(mb, c):
        f = plain(C["cabinet"], 280, 240, amp=3)
        for yy in (92, 186):
            f[yy - 2:yy + 2] *= 0.5
        for yy in (46, 140, 233):
            f[yy - 4:yy + 4, 105:135] = (150, 150, 152)
        mb.box(c(0, 0.35, 0), [0.60, 0.70, 0.44], {"-z": f}, default=C["cabinet"])
    add("obj_11", "drawer cabinet", "seat-height surface (chair, sofa, bed, stool…)", 0.08, 0.68, 1.34, 1.78, 0, 0.70,
        C["cabinet"], [("box", "body", [0, 0.35, 0], [0.60, 0.70, 0.44], C["cabinet"])], m_cab, (14, 480, 1380, 900, 1600))

    # 12 storage box on the cabinet
    def m_box(mb, c):
        fr = rectify("box", 300, 230)
        mb.box(c(0, 0.17, 0), [0.58, 0.34, 0.42], {"-z": fr, "+x": cv2.resize(fr, (220, 180)), "-x": cv2.resize(fr, (220, 180))},
               default=C["box"])
    add("obj_12", "storage box", "small item", 0.09, 0.67, 1.35, 1.77, 0.70, 1.04, C["box"],
        [("box", "body", [0, 0.17, 0], [0.58, 0.34, 0.42], C["box"])], m_box, (14, 470, 880, 900, 1450))

    # 13 chair (in front of the niche, back towards the west wall)
    def m_chair(mb, c):
        k = C["chair"]
        seat = rectify("chair_seat", 320, 200)
        mb.box(c(0.02, 0.43, 0), [0.46, 0.04, 0.48], {"+y": cv2.rotate(seat, cv2.ROTATE_90_COUNTERCLOCKWISE)}, default=k)
        for sx in (-1, 1):
            for sz in (-1, 1):
                mb.box(c(sx * 0.21, 0.21, sz * 0.22), [0.03, 0.42, 0.03], default=k)
        mb.box(c(-0.23, 0.69, 0), [0.03, 0.26, 0.44], {"+x": rectify("chair_back", 300, 180)}, default=k)
        for sz in (-1, 1):
            mb.box(c(-0.24, 0.65, sz * 0.24), [0.03, 0.45, 0.03], default=k)
        mb.box(c(-0.24, 0.85, 0), [0.035, 0.035, 0.52], default=k)
        for sz in (-1, 1):
            mb.box(c(-0.02, 0.62, sz * 0.25), [0.44, 0.03, 0.03], default=k)
    add("obj_13", "chair", "seat-height surface (chair, sofa, bed, stool…)", -1.38, -0.86, 0.38, 0.90, 0, 0.87, C["red_back"],
        [("box", "seat", [0.02, 0.225, 0], [0.48, 0.45, 0.50], C["chair"]),
         ("box", "back", [-0.235, 0.66, 0], [0.05, 0.42, 0.50], C["red_back"])], m_chair, (20, 120, 1230, 640, 1600), form="seat")

    # 14 steel wardrobe (west wall, faces +x)
    def m_ward(mb, c):
        mb.box(c(0, 0.99, 0), [0.50, 1.98, 0.92], {"+x": wardrobe_front()}, default=C["wardrobe"] * 0.92)
    add("obj_14", "steel wardrobe", "tall (cabinet, shelf, wardrobe, fridge…)", -1.44, -0.94, -1.29, -0.37, 0, 1.98,
        C["wardrobe"], [("box", "body", [0, 0.99, 0], [0.50, 1.98, 0.92], C["wardrobe"])], m_ward, (48, 0, 860, 900, 1600))
    return items


# ------------------------------------------------------------------ scene.json

def obj_record(it, scan_dir: Path, n_photos: int):
    x0, x1, z0, z1, y0, y1 = it["box"]
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    anchor = [round(cx, 3), round(y0, 3), round(cz, 3)]
    fp = [[x0, z0], [x1, z0], [x1, z1], [x0, z1]]
    fp = [[round(a, 3), round(b, 3)] for a, b in fp]
    i, cx0, cy0, cx1, cy1 = it["crop"]
    crop = photo(i)[cy0:cy1, cx0:cx1]
    cv2.imwrite(str(scan_dir / "objects" / f"{it['id']}.jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    prims = []
    for p in it["prims"]:
        kind, role, ctr, size, col = p
        d = {"type": kind, "role": role, "center": [round(v, 3) for v in ctr], "size": [round(v, 3) for v in size],
             "yaw_deg": 0.0, "color": hexof(col)}
        if kind == "cylinder":
            d["radius"] = round(size[0] / 2, 3)
        prims.append(d)
    o = {
        "id": it["id"], "label": it["label"], "label_source": "named from the photos",
        "shape_hint": it["hint"],
        "center": [round(cx, 3), round((y0 + y1) / 2, 3), round(cz, 3)],
        "size": [round(x1 - x0, 3), round(y1 - y0, 3), round(z1 - z0, 3)], "yaw_deg": 0.0,
        "footprint": fp, "bottom": round(y0, 3), "top": round(y1, 3), "color": it["color"], "points": 0,
        "provenance": "observed", "inferred": ["size and position measured from the photos (no depth model)"],
        "crop": f"objects/{it['id']}.jpg",
        "views": [{"kf": i, "frame": f"frames/{i:04d}.jpg", "frame_size": [900, 1600],
                   "bbox": [cx0, cy0, cx1, cy1], "visible": 1.0, "score": 1.0}],
        "anchor": anchor, "placement": {"anchor": list(anchor), "rotation_deg": 0.0},
        "moved": False, "model": f"objects/{it['id']}.glb", "model_kind": "mesh",
        "segmentation": "manual", "form": it["form"], "primitives": prims,
    }
    o["original"] = {k: copy.deepcopy(o[k]) for k in ("center", "yaw_deg", "footprint", "bottom", "top")}
    return o


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "objects").mkdir(parents=True)
    (OUT / "frames").mkdir()
    for i, p in enumerate(PHOTOS):
        shutil.copyfile(p, OUT / "frames" / f"{i:04d}.jpg")

    room = build_room()
    rs = trimesh.Scene()
    rs.add_geometry(room, node_name="room_surface", geom_name="room_surface")
    rs.export(str(OUT / "room_static.glb"))

    items = furniture()
    objs = []
    for it in items:
        x0, x1, z0, z1, y0, y1 = it["box"]
        anchor = np.array([(x0 + x1) / 2, y0, (z0 + z1) / 2])
        mb = MB()
        it["mesh"](mb, lambda dx, dy, dz, a=anchor: [a[0] + dx, a[1] + dy, a[2] + dz])
        mb.trimesh(origin=anchor).export(str(OUT / "objects" / f"{it['id']}.glb"))
        objs.append(obj_record(it, OUT, len(PHOTOS)))

    walls = [
        {"id": "wall_-z", "axis": "z", "position": Z0, "normal": [0.0, 0.0, 1.0], "tilt_deg": 0.0, "span": [X0, X1],
         "fit": {"axis_index": 2, "sign": -1.0, "a": -Z0, "b": 0.0, "margin": 0.02}},
        {"id": "wall_+x", "axis": "x", "position": X1, "normal": [-1.0, 0.0, 0.0], "tilt_deg": 0.0, "span": [Z0, Z1],
         "fit": {"axis_index": 0, "sign": 1.0, "a": X1, "b": 0.0, "margin": 0.02}},
        {"id": "wall_+z", "axis": "z", "position": Z1, "normal": [0.0, 0.0, -1.0], "tilt_deg": 0.0, "span": [X0, X1],
         "fit": {"axis_index": 2, "sign": 1.0, "a": Z1, "b": 0.0, "margin": 0.02}},
        {"id": "wall_-x", "axis": "x", "position": X0, "normal": [1.0, 0.0, 0.0], "tilt_deg": 0.0, "span": [Z0, Z1],
         "fit": {"axis_index": 0, "sign": -1.0, "a": -X0, "b": 0.0, "margin": 0.02}},
    ]
    structure = {"floor_y": 0.0, "ceiling_height": H, "walls": walls,
                 "openings": [{"kind": "door", "wall": "wall_+x", "z": [DOOR[0], DOOR[1]], "height": DOOR[2]},
                              {"kind": "passage", "wall": "wall_+z", "x": [OPEN[0], OPEN[1]], "height": OPEN[2]},
                              {"kind": "niche", "wall": "wall_-x", "z": [NICHE[0], NICHE[1]], "height": NICHE[2],
                               "depth": NICHE[3]}]}
    wall_hex = hexof(C["wall"])
    corners = [[X0, Z0], [X1, Z0], [X1, Z1], [X0, Z1]]
    blockout = {
        "floor": {"polygon": corners, "y": 0.0, "thickness": 0.05, "color": hexof(C["floor"])},
        "walls": [
            {"id": "wall_+x", "start": [X1, Z0], "end": [X1, Z1], "height": H, "thickness": 0.1, "outward": [1.0, 0.0, 0.0], "color": wall_hex},
            {"id": "wall_-x", "start": [X0, Z0], "end": [X0, Z1], "height": H, "thickness": 0.1, "outward": [-1.0, 0.0, 0.0], "color": wall_hex},
            {"id": "wall_+z", "start": [X0, Z1], "end": [X1, Z1], "height": H, "thickness": 0.1, "outward": [0.0, 0.0, 1.0], "color": wall_hex},
            {"id": "wall_-z", "start": [X0, Z0], "end": [X1, Z0], "height": H, "thickness": 0.1, "outward": [0.0, 0.0, -1.0], "color": wall_hex},
        ],
        "ceiling_height": H, "corners": corners,
        "note": "simple shapes: floor slab, one slab per wall, objects as boxes / cylinders / tables / seats",
    }
    wl = objmod.walls_from_structure(structure)
    rels = objmod.relationships_from_boxes(objs, wl, 1.0)

    # sanity: every object must be valid where it stands (same rules as a move)
    bad = scene_edit.check({"objects": objs, "structure": structure, "metric": True,
                            "room": {"width": X1 - X0, "depth": Z1 - Z0, "height": H}},
                           [{"id": o["id"], "anchor": o["anchor"], "rotation_deg": 0.0} for o in objs])
    if bad:
        raise SystemExit(f"initial layout breaks the placement rules: {bad}")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sid = OUT.name
    room_tm = room
    scene = {
        "scene_id": sid, "id": sid, "revision": "capture_001", "capture_revision": "capture_001", "branch": "main",
        "units": "metres", "coordinate_system": "right-handed-y-up",
        "origin": "floor under the spot the photos were taken from; -z is the clock wall (same frame as scan 20261130-211547-7b12)",
        "created": now, "updated": now, "final": True, "engine": "manual",
        "model": "modelled from photos (no depth model)", "metric": True,
        "frames_used": len(PHOTOS), "keyframes": len(PHOTOS), "skipped_frames": 0, "points": None,
        "room": {"width": round(X1 - X0, 3), "depth": round(Z1 - Z0, 3), "height": H, "units": "m", "floor_found": True,
                 "bounds": {"min": [X0, 0.0, Z0], "max": [X1, H, Z1]}},
        "capture": {"mode": "quick", "spot": "middle",
                    "reconstruction": f"modelled by hand from {len(PHOTOS)} photos, sizes from the earlier DA3 scan"},
        "objects": objs, "relationships": rels, "constraints": [], "structure": structure,
        "segmentation": {"method": "manual (named from the photos)", "refined": 0, "split": 0},
        "masks": None, "depth_filter": None, "blockout": blockout, "edits": [],
        "cameras": [], "coverage": {},
        "provenance": {
            "geometry_source": "hand-modelled from the hall photos; room size from scan 20261130-211547-7b12 (DA3 metric)",
            "colour_source": "perspective-corrected crops of the photos, baked into vertex colours",
            "inferred": [{"what": "sizes", "method": "estimated from the photos to a few centimetres; not measured with a tape"},
                         {"what": "wardrobe lower front, bed near edge, backs of furniture", "method": "not in any photo; coloured like the visible parts"}],
        },
        "mesh": {"vertices": int(len(room_tm.vertices)), "faces": int(len(room_tm.faces)), "estimated_floor": 0.0},
        "files": {"room_static": "room_static.glb", "mesh": "mesh.glb", "blockout": "blockout.glb",
                  "segmented": "segmented.glb", "objects_sheet": "objects/sheet.jpg"},
        "timing": {},
    }
    sheet = objmod.make_sheet(objs, OUT)
    scene["files"]["objects_sheet"] = sheet
    primitives.export_glb(OUT / "blockout.glb", blockout, objs)
    scene_edit.export_segmented(OUT, objs)
    shutil.copyfile(OUT / "segmented.glb", OUT / "mesh.glb")
    (OUT / "scene.json").write_text(json.dumps(scene, indent=1))
    shutil.copyfile(PHOTOS[1], OUT / "thumb.jpg")
    print("objects:", len(objs), "relationships:", len(rels))
    for r in rels:
        if r["predicate"] == "on" and r["object"] != "floor":
            print("  on:", r)
    print("room tris:", len(room_tm.faces))


if __name__ == "__main__":
    main()
