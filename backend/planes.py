"""Manhattan-world shell planes, shared by the mesh and the blockout.

The scene is already gravity- and yaw-aligned (floor near y = 0, walls near the ±x / ±z
axes). Marching cubes over a voxel TSDF leaves those surfaces wavy and their corners rounded;
the real room is a handful of flat planes meeting at right angles. This module finds those
planes from the fused geometry and gives the mesh a way to snap onto them, so flat surfaces
come out dead flat and wall/floor corners come out as crisp 90° creases.

Nothing here adds a dependency: pure numpy, plus trimesh (already required) for the caller.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("worldcraft.planes")


def detect_shell(V: np.ndarray, N: np.ndarray, voxel: float, unit: float = 1.0) -> list[dict]:
    """Find the room shell: the floor, the ceiling and the outermost wall on each side.

    V: vertex positions (room frame, y up). N: per-vertex normals.
    Returns a list of planes, each {"axis": 0|1|2, "value": float, "sign": +1|-1, "kind": str,
    "support": int}. `sign` is the outward direction along the axis; a vertex belongs to the
    plane when its normal points roughly along ±axis and it sits within a band of `value`.
    """
    planes: list[dict] = []
    if len(V) < 200:
        return planes
    band = 2.6 * voxel                       # how far a surface vertex may ripple off its plane
    lo = np.percentile(V, 0.5, axis=0)
    hi = np.percentile(V, 99.5, axis=0)

    # Floor: the big horizontal surface near y = 0 (we aligned it there).
    floor_sel = (V[:, 1] < lo[1] + 0.12 * (hi[1] - lo[1])) & (np.abs(N[:, 1]) > 0.80)
    if floor_sel.sum() >= max(300, 0.01 * len(V)):
        y = _robust_peak(V[floor_sel, 1], band)
        planes.append({"axis": 1, "value": y, "sign": -1.0, "kind": "floor", "support": int(floor_sel.sum())})
    else:
        planes.append({"axis": 1, "value": 0.0, "sign": -1.0, "kind": "floor", "support": 0})

    # Ceiling: the big horizontal surface near the top (often only partly seen — keep it optional).
    ceil_sel = (V[:, 1] > hi[1] - 0.12 * (hi[1] - lo[1])) & (np.abs(N[:, 1]) > 0.80)
    if ceil_sel.sum() >= max(800, 0.02 * len(V)):
        y = _robust_peak(V[ceil_sel, 1], band)
        if y - planes[0]["value"] > 1.2 * unit:          # a real ceiling, not a high shelf
            planes.append({"axis": 1, "value": y, "sign": +1.0, "kind": "ceiling", "support": int(ceil_sel.sum())})

    # The four side walls: the outermost vertical surface facing each of ±x, ±z.
    for axis in (0, 2):
        vert = np.abs(N[:, axis]) > 0.80
        if vert.sum() < 200:
            continue
        coord = V[vert, axis]
        for sign in (+1.0, -1.0):
            # the wall is at the far edge in this direction; take a robust extreme, then its surface.
            edge = np.percentile(coord, 99.3 if sign > 0 else 0.7)
            near = np.abs(coord - edge) < band
            if near.sum() < max(150, 0.004 * len(V)):
                continue
            value = float(np.median(coord[near]))
            # only trust it as a wall if it really is near the room's outer bound on that side
            bound = hi[axis] if sign > 0 else lo[axis]
            if abs(value - bound) > 0.18 * unit:
                continue
            planes.append({"axis": axis, "value": value, "sign": sign,
                           "kind": f"wall_{'+' if sign > 0 else '-'}{'x' if axis == 0 else 'z'}",
                           "support": int(near.sum())})
    log.info("Shell planes: %s", ", ".join(f"{p['kind']}={p['value']:.3f}" for p in planes))
    return planes


def _robust_peak(x: np.ndarray, band: float) -> float:
    """The densest value in x (a mode), found by two passes of a trimmed mean around the median."""
    v = float(np.median(x))
    for _ in range(3):
        near = x[np.abs(x - v) < band]
        if len(near) < 10:
            break
        v = float(np.mean(near))
    return v


def classify(V: np.ndarray, N: np.ndarray, planes: list[dict], voxel: float):
    """Assign each vertex to at most one shell plane. Returns an int array (plane index or -1).

    A vertex joins a plane when its normal is aligned with the plane's axis and it sits either
    just inside the plane (within a band) or anywhere outside it. Marching cubes bulges the shell
    a voxel or two past the true wall/floor, so the outside catch is generous: everything beyond a
    shell plane is noise that belongs on it. When two planes are both close (a corner) the nearer
    one wins, so the two flattened surfaces meet along a sharp intersection line."""
    assign = np.full(len(V), -1, np.int32)
    best = np.full(len(V), np.inf)
    inner = 2.6 * voxel          # how far inside the room a surface vertex may ripple
    outer = 3.4 * voxel          # overshoot past the plane to reclaim (kept small so no vertex is
    #                              snapped a long way, which would fold the junction into spikes)
    for pi, p in enumerate(planes):
        ax = p["axis"]
        s = p["sign"] * (V[:, ax] - p["value"])     # + = outside the room (past the plane)
        aligned = np.abs(N[:, ax]) > 0.70
        d = np.abs(V[:, ax] - p["value"])
        cand = aligned & (s > -inner) & (s < outer) & (d < best)
        assign[cand] = pi
        best[cand] = d[cand]
    return assign


def snap(V: np.ndarray, assign: np.ndarray, planes: list[dict]) -> np.ndarray:
    """Move every classified vertex exactly onto its plane (one coordinate only, so it is free to
    slide within the plane). Returns a modified copy."""
    out = V.copy()
    for pi, p in enumerate(planes):
        m = assign == pi
        if m.any():
            out[m, p["axis"]] = p["value"]
    return out
