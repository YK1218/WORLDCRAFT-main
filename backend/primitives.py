"""Simple shapes ("blockout"): the room and every object as a few clean geometric figures.

Instead of the detailed scanned mesh, each object becomes boxes and cylinders that keep what
matters for rearranging it: where it is, how big it is, its colour and its rough form.

  room     floor slab (the room's outline) + one wall slab per wall found, ceiling height
  object   one of:
    table    a top slab on legs (legs found in the scan, or 4 guessed ones marked inferred)
    seat     a seat block + a backrest on the side where the scan shows one (chairs, sofas)
    round    a cylinder (bins, pots, round stools, columns)
    box      a single box (cabinets, boxes, beds without a headboard, anything else)

Parts are stored per object in scene.json as "primitives", in the same frame as the object's
scanned model (metres, room axes, relative to the object's anchor), so the viewer can draw and
move either one. Everything is also exported as blockout.glb (opens in Blender, Unity, three.js).
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from . import objects as objmod

log = logging.getLogger("worldcraft.shapes")


def _hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*[int(np.clip(c, 0, 255)) for c in rgb])


def build(result: dict, pts: np.ndarray, cols: np.ndarray, unit: float = 1.0) -> dict:
    """Fill every object's "primitives" and return the room blockout. result: from objects.segment
    (+ SAM + split_scene), still holding "_points", "_walls", "_floor_cut"."""
    u = unit
    for o, (P, C) in zip(result["objects"], result["_points"]):
        try:
            o["primitives"], o["form"] = fit_object(o, P, C, u)
        except Exception:
            log.exception("Shape fit failed for %s; using its box", o["id"])
            o["primitives"], o["form"] = [_box_part(o, [0, o["size"][1] / 2, 0], o["size"], o["color"], "body")], "box"
    room = room_blockout(result, pts, cols, u)
    log.info("Shapes: %s", ", ".join(f"{o['id']}={o['form']}" for o in result["objects"]))
    return room


# ------------------------------------------------------------------ objects

def _frame(o):
    """Object frame: anchor + rotation about y (three.js rotation.y = yaw)."""
    a = np.array(o["anchor"], dtype=np.float64)
    phi = math.radians(o.get("original", o)["yaw_deg"])
    return a, phi, math.cos(phi), math.sin(phi)


def _to_local(P, a, c, s):
    d = P - a
    return np.column_stack([c * d[:, 0] - s * d[:, 2], d[:, 1], s * d[:, 0] + c * d[:, 2]])


def _part(kind, qc, size, color, role, c, s, phi, inferred=False, radius=None):
    """A part centred at qc in the object's own axes -> stored relative to the anchor in room axes."""
    dx = c * qc[0] + s * qc[2]
    dz = -s * qc[0] + c * qc[2]
    p = {"type": kind, "role": role, "center": [round(float(dx), 3), round(float(qc[1]), 3), round(float(dz), 3)],
         "size": [round(float(v), 3) for v in size], "yaw_deg": round(math.degrees(phi), 2), "color": color}
    if radius is not None:
        p["radius"] = round(float(radius), 3)
    if inferred:
        p["inferred"] = True
    return p


def _box_part(o, qc, size, color, role):
    a, phi, c, s = _frame(o)
    return _part("box", qc, size, color, role, c, s, phi)


def fit_object(o, P, C, u):
    a, phi, c, s = _frame(o)
    sx, h, sz = o["size"]
    base_col = o["color"]
    if len(P) < 30:
        return [_part("box", [0, h / 2, 0], [sx, h, sz], base_col, "body", c, s, phi)], "box"
    Q = _to_local(P.astype(np.float64), a, c, s)
    keep = (np.abs(Q[:, 0]) <= sx / 2 + 0.03 * u) & (np.abs(Q[:, 2]) <= sz / 2 + 0.03 * u) & \
           (Q[:, 1] >= -0.03 * u) & (Q[:, 1] <= h + 0.03 * u)
    Q, C = Q[keep], C[keep]
    if len(Q) < 30:
        return [_part("box", [0, h / 2, 0], [sx, h, sz], base_col, "body", c, s, phi)], "box"

    def col(mask):
        return _hex(np.median(C[mask], axis=0)) if mask.sum() >= 5 else base_col

    # layer occupancy on a 4 cm grid over the box
    cell = 0.04 * u
    nx, nz = max(1, int(math.ceil(sx / cell))), max(1, int(math.ceil(sz / cell)))
    ny = max(1, int(math.ceil(h / cell)))
    ix = np.clip(((Q[:, 0] + sx / 2) / cell).astype(int), 0, nx - 1)
    iz = np.clip(((Q[:, 2] + sz / 2) / cell).astype(int), 0, nz - 1)
    iy = np.clip((Q[:, 1] / cell).astype(int), 0, ny - 1)
    occ_grid = np.zeros((ny, nx, nz), bool)
    occ_grid[iy, ix, iz] = True
    occ = occ_grid.reshape(ny, -1).sum(axis=1) / float(nx * nz)

    # round?
    rnd = _round_fit(Q, h, u, sx, sz)
    if rnd is not None and sx > 0.12 * u:
        cx, cz, r = rnd
        return [_part("cylinder", [cx, h / 2, cz], [2 * r, h, 2 * r], col(np.ones(len(Q), bool)), "body",
                      c, s, phi, radius=r)], "round"

    # only its top was seen (sides/legs hidden from the scan spot). A broad flat slab at desk/table
    # height with an empty underside is almost certainly a table: give it a top on 4 inferred legs
    # instead of collapsing it into a solid box (Task 4), so it reads and moves like a table.
    if o.get("inferred"):
        table = _inferred_table(Q, occ, cell, ny, sx, sz, h, base_col, col, c, s, phi, u)
        if table is not None:
            return table, "table"
        return [_part("box", [0, h / 2, 0], [sx, h, sz], col(np.ones(len(Q), bool)), "body", c, s, phi)], "box"

    # seat: a broad level at seat height with a backrest strip above it on one side
    seat = _seat(Q, occ, cell, sx, sz, h, u)
    if seat is not None:
        ys, side, depth = seat
        parts = [_part("box", [0, ys / 2, 0], [sx, ys, sz], col(Q[:, 1] <= ys), "seat", c, s, phi)]
        bh = h - ys
        if side in ("+x", "-x"):
            sg = 1 if side == "+x" else -1
            qc = [sg * (sx / 2 - depth / 2), ys + bh / 2, 0]
            size = [depth, bh, sz]
            m = (Q[:, 1] > ys) & (sg * Q[:, 0] > sx / 2 - depth - 0.03 * u)
        else:
            sg = 1 if side == "+z" else -1
            qc = [0, ys + bh / 2, sg * (sz / 2 - depth / 2)]
            size = [sx, bh, depth]
            m = (Q[:, 1] > ys) & (sg * Q[:, 2] > sz / 2 - depth - 0.03 * u)
        parts.append(_part("box", qc, size, col(m), "back", c, s, phi))
        return parts, "seat"

    # table: a dense top slab, almost nothing under it except legs
    if h > 0.3 * u and sx * sz > 0.08 * u * u:
        top_rows = np.flatnonzero(occ >= 0.3)
        if len(top_rows):
            top = top_rows.max()
            j = top
            while j - 1 >= 0 and occ[j - 1] >= 0.3:
                j -= 1
            slab_lo = j * cell
            below = occ[int(0.1 * ny): j]
            thin = (h - slab_lo) < max(0.25 * h, 0.12 * u)   # a table top is a slab, not a block
            if thin and top * cell > 0.5 * h and slab_lo > 0.35 * h and len(below) and below.mean() < 0.15:
                parts = _table(Q, C, occ_grid, cell, sx, sz, h, slab_lo, j, base_col, col, c, s, phi, u)
                if parts is not None:
                    return parts, "table"

    return [_part("box", [0, h / 2, 0], [sx, h, sz], col(np.ones(len(Q), bool)), "body", c, s, phi)], "box"


def _round_fit(Q, h, u, sx, sz):
    """Circle through the object's sides seen from above; None if it isn't round."""
    side = Q[(Q[:, 1] > 0.1 * h) & (Q[:, 1] < 0.85 * h)]
    if len(side) < 60:
        return None
    x, z = side[:, 0], side[:, 2]
    A = np.column_stack([2 * x, 2 * z, np.ones(len(x))])
    b = x * x + z * z
    try:
        (cx, cz, k), *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    r2 = k + cx * cx + cz * cz
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    d = np.hypot(x - cx, z - cz)
    resid = float(np.median(np.abs(d - r)))
    ang = np.sort(np.arctan2(z - cz, x - cx))
    gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * np.pi]))
    span = 2 * np.pi - gaps.max()
    if not (0.05 * u < r < 1.0 * u) or resid > min(0.08 * r, 0.025 * u) or span < math.radians(110):
        return None
    # flat faces fit the box outline better than any circle: only round if the circle wins clearly
    edge = np.minimum(np.abs(sx / 2 - np.abs(x)), np.abs(sz / 2 - np.abs(z)))
    if resid > 0.5 * float(np.median(edge)):
        return None
    return float(cx), float(cz), r


def _table(Q, C, occ_grid, cell, sx, sz, h, slab_lo, j, base_col, col, c, s, phi, u):
    from scipy import ndimage

    thick = max(h - slab_lo, 0.03 * u)
    parts = [_part("box", [0, slab_lo + thick / 2, 0], [sx, thick, sz], col(Q[:, 1] >= slab_lo), "top", c, s, phi)]
    # legs are vertical: cells under the top that are filled over much of its height (not stray points)
    lower = occ_grid[: max(1, j)].sum(axis=0) >= max(2, 0.35 * j)
    lab, n = ndimage.label(lower, structure=np.ones((3, 3), bool))
    legs = []
    for k in range(1, n + 1):
        cells = np.argwhere(lab == k)
        if len(cells) < 1:
            continue
        x0, z0 = cells.min(axis=0) * cell - [sx / 2, sz / 2]
        x1, z1 = (cells.max(axis=0) + 1) * cell - [sx / 2, sz / 2]
        w, d = x1 - x0, z1 - z0
        if w > 0.85 * sx and d > 0.85 * sz:  # under the top is as wide as the top: just a solid block
            return None
        if w > 0.6 * sx and d > 0.6 * sz:   # a solid base, not legs
            legs = [("pedestal", (x0 + x1) / 2, (z0 + z1) / 2, w, d)]
            break
        if (w > 0.4 * sx and w > 0.2 * u) or (d > 0.4 * sz and d > 0.2 * u):
            return None                      # a long side panel: a solid body seen from one side
        if max(w, d) > 0.25 * u:
            continue                         # not leg-shaped (shadow, clutter under it)
        legs.append(("leg", (x0 + x1) / 2, (z0 + z1) / 2, max(w, 0.04 * u), max(d, 0.04 * u)))
    inferred = False
    # 2-3 legs in corners: the hidden ones are in the other corners
    corner = {}
    for role, x, z, w, d in legs:
        if role == "leg" and abs(x) > 0.3 * sx and abs(z) > 0.3 * sz:
            corner[(int(np.sign(x)), int(np.sign(z)))] = (w, d)
    guessed = []
    if 2 <= len(corner) < 4:
        w, d = next(iter(corner.values()))
        xs = np.mean([abs(x) for r, x, z, *_ in legs if r == "leg"])
        zs = np.mean([abs(z) for r, x, z, *_ in legs if r == "leg"])
        for gx in (-1, 1):
            for gz in (-1, 1):
                if (gx, gz) not in corner:
                    guessed.append(("leg", gx * xs, gz * zs, w, d))
    if not legs:
        inferred = True
        lw = min(0.06 * u, 0.2 * min(sx, sz))
        for gx in (-1, 1):
            for gz in (-1, 1):
                legs.append(("leg", gx * (sx / 2 - lw), gz * (sz / 2 - lw), lw, lw))
    leg_col = col(Q[:, 1] < slab_lo)
    for role, x, z, w, d in legs[:8]:
        parts.append(_part("box", [x, slab_lo / 2, z], [w, slab_lo, d], leg_col, role, c, s, phi, inferred=inferred))
    for role, x, z, w, d in guessed:
        parts.append(_part("box", [x, slab_lo / 2, z], [w, slab_lo, d], leg_col, role, c, s, phi, inferred=True))
    return parts


def _inferred_table(Q, occ, cell, ny, sx, sz, h, base_col, col, c, s, phi, u):
    """A table whose legs the scan never saw: a thin top slab at table/desk height plus four
    symmetric legs, all marked inferred. Returns the parts, or None if it isn't a flat-topped
    table (then the caller keeps the solid box)."""
    top_rows = np.flatnonzero(occ >= 0.3)
    if not len(top_rows):
        return None
    top = int(top_rows.max())
    j = top
    while j - 1 >= 0 and occ[j - 1] >= 0.3:
        j -= 1
    slab_lo = j * cell
    below = occ[int(0.1 * ny): j]
    thin = (h - slab_lo) < max(0.25 * h, 0.12 * u)
    if not (thin and top * cell > 0.5 * h and slab_lo > 0.35 * h and 0.5 * u <= h <= 1.2 * u
            and sx * sz > 0.08 * u * u and len(below) and below.mean() < 0.2):
        return None
    thick = max(h - slab_lo, 0.03 * u)
    parts = [_part("box", [0, slab_lo + thick / 2, 0], [sx, thick, sz], col(Q[:, 1] >= slab_lo), "top", c, s, phi)]
    lw = min(0.06 * u, 0.2 * min(sx, sz))
    for gx in (-1, 1):
        for gz in (-1, 1):
            parts.append(_part("box", [gx * (sx / 2 - lw), slab_lo / 2, gz * (sz / 2 - lw)],
                               [lw, slab_lo, lw], base_col, "leg", c, s, phi, inferred=True))
    return parts


def _seat(Q, occ, cell, sx, sz, h, u):
    ny = len(occ)
    best = None
    for j in range(ny):
        y = (j + 1) * cell
        if 0.25 * u <= y <= 0.7 * u and occ[j] >= 0.35:
            best = j
    if best is None:
        return None
    ys = (best + 1) * cell
    if h - ys < 0.18 * u:
        return None
    above = Q[Q[:, 1] > ys + 0.05 * u]
    if len(above) < 20:
        return None
    # the backrest is a strip along one edge
    for axis, length, names in ((0, sx, ("-x", "+x")), (2, sz, ("-z", "+z"))):
        lo, hi = np.percentile(above[:, axis], [3, 97])
        depth = hi - lo
        if depth <= 0.4 * length:
            if hi > length / 2 - 0.15 * length:
                return ys, names[1], max(depth, 0.05 * u)
            if lo < -length / 2 + 0.15 * length:
                return ys, names[0], max(depth, 0.05 * u)
    return None


# ------------------------------------------------------------------ room

def room_blockout(result: dict, pts: np.ndarray, cols: np.ndarray, u: float) -> dict:
    walls = result.get("_walls", [])
    floor_cut = result.get("_floor_cut", 0.04 * u)
    y = pts[:, 1]
    top = float(np.percentile(y, 99.5))
    floor_m = y < floor_cut
    floor_col = _hex(np.median(cols[floor_m], axis=0)) if floor_m.sum() > 20 else "#8c7a66"
    lo = np.percentile(pts[:, [0, 2]], 1, axis=0)
    hi = np.percentile(pts[:, [0, 2]], 99, axis=0)
    # room rectangle from the walls (their middle lines), else from the points
    pos = {}
    for w in walls:
        mid = 0.5 * (w["span"][0] + w["span"][1])
        pos[(w["axis"], w["sign"])] = w["sign"] * (w["a"] + w["b"] * mid)
    x0 = pos.get((0, -1.0), lo[0]); x1 = pos.get((0, 1.0), hi[0])
    z0 = pos.get((2, -1.0), lo[1]); z1 = pos.get((2, 1.0), hi[1])
    floor = {"polygon": [[round(float(a), 3), round(float(b), 3)] for a, b in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))],
             "y": 0.0, "thickness": round(0.05 * u, 3), "color": floor_col}
    out_walls = []
    band = (y > floor_cut + 0.2 * u) & (y < top - 0.2 * u)
    for w in walls:
        # Lay each wall on the exact room rectangle so neighbouring walls meet at the shared corner
        # with a crisp right angle (Task 2), instead of each wall floating at its own tilted line.
        if w["axis"] == 0:
            cx = x0 if w["sign"] < 0 else x1
            start, end = [round(float(cx), 3), round(float(z0), 3)], [round(float(cx), 3), round(float(z1), 3)]
        else:
            cz = z0 if w["sign"] < 0 else z1
            start, end = [round(float(x0), 3), round(float(cz), 3)], [round(float(x1), 3), round(float(cz), 3)]
        near = band & (np.abs(objmod._wall_dist(pts, w)) < w["margin"] + 0.02 * u)
        out_walls.append({"id": w["id"], "start": start, "end": end, "height": round(top, 3),
                          "thickness": round(0.1 * u, 3),
                          "outward": [w["sign"] if w["axis"] == 0 else 0.0, 0.0, w["sign"] if w["axis"] == 2 else 0.0],
                          "color": _hex(np.median(cols[near], axis=0)) if near.sum() > 20 else "#c8c4bc"})
    return {"floor": floor, "walls": out_walls, "ceiling_height": round(top, 3),
            "corners": [[round(float(a), 3), round(float(b), 3)] for a, b in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))],
            "note": "simple shapes: floor slab, one axis-aligned slab per wall found (meeting at exact "
                    "right-angle corners), objects as boxes / cylinders"}


# ------------------------------------------------------------------ export

def export_glb(path: Path, blockout: dict, objs: list[dict]) -> None:
    """Everything as simple shapes at its current place, one node per object."""
    import trimesh

    scene = trimesh.Scene()

    def colored(m, hexcol):
        rgb = [int(hexcol[i:i + 2], 16) for i in (1, 3, 5)]
        m.visual.face_colors = np.tile([*rgb, 255], (len(m.faces), 1))
        return m

    f = blockout["floor"]
    poly = np.array(f["polygon"])
    (x0, z0), (x1, z1) = poly.min(axis=0), poly.max(axis=0)
    fl = trimesh.creation.box(extents=[x1 - x0, f["thickness"], z1 - z0])
    fl.apply_translation([(x0 + x1) / 2, -f["thickness"] / 2, (z0 + z1) / 2])
    scene.add_geometry(colored(fl, f["color"]), node_name="floor", geom_name="floor")
    for w in blockout["walls"]:
        (ax, az), (bx, bz) = w["start"], w["end"]
        L = math.hypot(bx - ax, bz - az)
        o = w["outward"]
        t = w["thickness"]
        m = trimesh.creation.box(extents=[L, w["height"], t])
        ang = math.atan2(bz - az, bx - ax)
        T = trimesh.transformations.rotation_matrix(-ang, [0, 1, 0])
        m.apply_transform(T)
        m.apply_translation([(ax + bx) / 2 + o[0] * t / 2, w["height"] / 2, (az + bz) / 2 + o[2] * t / 2])
        scene.add_geometry(colored(m, w["color"]), node_name=w["id"], geom_name=w["id"])
    from .appearance import part_color

    for o in objs:
        paint = (o.get("appearance") or {}).get("color")
        pl = o.get("placement") or {"anchor": o["anchor"], "rotation_deg": 0}
        R = trimesh.transformations.rotation_matrix(math.radians(pl["rotation_deg"]), [0, 1, 0])
        for k, p in enumerate(o.get("primitives", [])):
            if p["type"] == "cylinder":
                m = trimesh.creation.cylinder(radius=p["radius"], height=p["size"][1], sections=32)
                m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
            else:
                m = trimesh.creation.box(extents=p["size"])
                m.apply_transform(trimesh.transformations.rotation_matrix(math.radians(p["yaw_deg"]), [0, 1, 0]))
            m.apply_translation(p["center"])
            m.apply_transform(R)
            m.apply_translation(pl["anchor"])
            col = part_color(p["color"], o.get("color") or p["color"], paint) if paint else p["color"]
            scene.add_geometry(colored(m, col), node_name=f"{o['id']}_{p['role']}_{k}", geom_name=f"{o['id']}_{k}")
    tmp = path.with_suffix(".tmp.glb")
    scene.export(str(tmp))
    tmp.replace(path)
