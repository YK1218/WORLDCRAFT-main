"""Make the scanned room editable: each object becomes its own movable model, and moves are
checked so a placement is only kept when it is physically valid.

Files written next to the scan (all in the room frame, metres, y up):
  room_static.glb       the room with every object cut out; floor under objects filled flat
                        (node "under_objects", listed as inferred) so moving one leaves no hole
  objects/obj_NN.glb    each object's own piece of the mesh, centred on its anchor
  objects/obj_NN.ply    the same object as coloured points (always written; used when there is no mesh)

An object's anchor is the middle of its box's footprint, at its bottom. Its placement is
{"anchor": [x, y, z], "rotation_deg": r}: the model is turned by r about +y and moved so its
anchor sits at that point. The original placement is kept, so every move can be undone.

Placement rules (web/js/arrange.js applies the same ones while you drag):
  1. inside the room: every corner of its footprint on the room side of every wall
  2. standing on something: the floor, or the top of an object whose footprint holds its middle
     and is not much smaller than it
  3. not bumping into anything: its box doesn't overlap another object's box
"""
from __future__ import annotations

import copy
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import objects as objmod

log = logging.getLogger("worldcraft.edit")


# ------------------------------------------------------------------ splitting the model

def split_scene(scan_dir: Path, result: dict, fused=None, fill=None, voxel: float | None = None) -> dict:
    """Cut every object out of the room mesh. result: from objects.segment (+ SAM), still holding
    the private "_points". Fills in each object's anchor, placement and model file."""
    import trimesh
    from scipy.spatial import cKDTree

    objs = result["objects"]
    pts = result["_points"]
    walls = result.get("_walls", [])
    u = result.get("_unit", 1.0)
    floor_cut = result.get("_floor_cut", 0.04 * u)
    odir = scan_dir / "objects"
    odir.mkdir(parents=True, exist_ok=True)

    from .geometry import write_ply

    for o, (P, C) in zip(objs, pts):
        o["anchor"] = [o["center"][0], o["bottom"], o["center"][2]]
        o["placement"] = {"anchor": list(o["anchor"]), "rotation_deg": 0.0}
        o["original"] = {k: copy.deepcopy(o[k]) for k in ("center", "yaw_deg", "footprint", "bottom", "top")}
        if len(P) > 60_000:
            sel = np.random.default_rng(0).choice(len(P), 60_000, replace=False)
            P, C = P[sel], C[sel]
        write_ply(odir / f"{o['id']}.ply", (P - np.array(o["anchor"])).astype(np.float32), C)
        o["points_file"] = f"objects/{o['id']}.ply"
        o["model"] = o["points_file"]
        o["model_kind"] = "points"

    info = {"room": None, "objects_with_mesh": 0}
    if fused is None or not objs:
        return info

    voxel = voxel or float(fused.metadata.get("voxel", 0.03 * u))
    V = np.asarray(fused.vertices)
    F = np.asarray(fused.faces)
    VC = np.asarray(fused.visual.vertex_colors)[:, :4]
    cent = V[F].mean(axis=1)
    allP = np.concatenate([p for p, _ in pts])
    lab = np.concatenate([np.full(len(p), i) for i, (p, _) in enumerate(pts)])
    tree = cKDTree(allP)
    # 1) faces inside an object's box (a little larger than the box) belong to it
    owner = np.full(len(cent), -1)
    best_d = np.full(len(cent), np.inf)
    pad = 0.03 * u + 0.5 * voxel
    for i, o in enumerate(objs):
        fp = np.array(o["footprint"], dtype=np.float64)
        c0 = fp.mean(axis=0)
        grow = fp + (fp - c0) / np.maximum(np.linalg.norm(fp - c0, axis=1, keepdims=True), 1e-9) * pad * 1.42
        lo, hi = grow.min(axis=0), grow.max(axis=0)
        cand = np.flatnonzero((cent[:, 0] >= lo[0]) & (cent[:, 0] <= hi[0]) & (cent[:, 2] >= lo[1]) & (cent[:, 2] <= hi[1])
                              & (cent[:, 1] >= o["bottom"] - pad) & (cent[:, 1] <= o["top"] + pad))
        if len(cand) == 0:
            continue
        inside = np.array([objmod.point_in_poly(x, z, grow.tolist()) for x, z in cent[cand][:, [0, 2]]])
        cand = cand[inside]
        dd, _ = cKDTree(pts[i][0]).query(cent[cand])
        better = dd < best_d[cand]
        owner[cand[better]] = i
        best_d[cand[better]] = dd[better]
    # 2) plus faces right on an object's points just outside its box (legs, handles)
    d, idx = tree.query(cent, distance_upper_bound=max(0.03 * u, 1.0 * voxel))
    near = np.isfinite(d) & (owner < 0)
    owner[near] = lab[np.minimum(idx[near], len(lab) - 1)]
    owner[cent[:, 1] < 0.6 * floor_cut] = -1                     # the floor stays with the room
    for w in walls:
        owner[objmod._wall_dist(cent, w) >= -w["margin"]] = -1   # so do the walls

    for i, o in enumerate(objs):
        fi = np.flatnonzero(owner == i)
        if len(fi) < 40:
            continue
        sub = _submesh(V, F, VC, fi, np.array(o["anchor"]))
        path = odir / f"{o['id']}.glb"
        sub.export(str(path))
        o["model"] = f"objects/{o['id']}.glb"
        o["model_kind"] = "mesh"
        info["objects_with_mesh"] += 1

    static = _submesh(V, F, VC, np.flatnonzero(owner < 0), np.zeros(3))
    patch, area = _floor_under(objs, V, VC, floor_cut, u)
    scene = trimesh.Scene()
    scene.add_geometry(static, node_name="room_surface", geom_name="room_surface")
    if fill is not None:
        scene.add_geometry(fill, node_name="estimated_floor", geom_name="estimated_floor")
    if patch is not None:
        scene.add_geometry(patch, node_name="under_objects", geom_name="under_objects")
    tmp = scan_dir / "room_static.tmp.glb"
    scene.export(str(tmp))
    tmp.replace(scan_dir / "room_static.glb")
    info["room"] = "room_static.glb"
    info["under_objects_area"] = round(area, 2)
    return info


def _submesh(V, F, VC, face_idx, origin):
    import trimesh

    f = F[face_idx]
    used, inv = np.unique(f.ravel(), return_inverse=True)
    return trimesh.Trimesh(vertices=(V[used] - origin).astype(np.float32), faces=inv.reshape(-1, 3),
                           vertex_colors=VC[used], process=False)


def _floor_under(objs, V, VC, floor_cut, u):
    """Flat floor where each floor-standing object was, coloured like the floor around it."""
    import trimesh

    floor = V[:, 1] < floor_cut
    verts, faces, cols = [], [], []
    area = 0.0
    for o in objs:
        if o["bottom"] > 0.03 * u:
            continue
        fp = np.array(o["footprint"], dtype=np.float64)
        c = fp.mean(axis=0)
        fp = c + (fp - c) * (1 + 0.06 * u / max(1e-6, np.linalg.norm(fp - c, axis=1).mean()))
        dist = np.hypot(V[:, 0] - c[0], V[:, 2] - c[1])
        col = np.median(VC[floor, :3], axis=0) if floor.sum() else np.array([128, 120, 110])
        reach = np.linalg.norm(fp - c, axis=1).max()
        for r in (0.5, 1.0, 2.0):   # nearest ring of real floor around it
            near = floor & (dist < reach + r * u)
            if near.sum() > 30:
                col = np.median(VC[near, :3], axis=0)
                break
        b = len(verts)
        for x, z in fp:
            verts.append([x, 0.002 * u, z])
            cols.append([*col.astype(np.uint8), 255])
        faces += [[b, b + 2, b + 1], [b, b + 3, b + 2]]
        area += objmod.poly_area(fp.tolist())
    if not verts:
        return None, 0.0
    m = trimesh.Trimesh(vertices=np.array(verts, np.float32), faces=np.array(faces),
                        vertex_colors=np.array(cols, np.uint8), process=False)
    m.fix_normals()
    return m, area


# ------------------------------------------------------------------ moving objects

def posed(o: dict, anchor, rot_deg: float) -> dict:
    """The object's box if its anchor were at `anchor`, turned by rot_deg from the original."""
    orig = o.get("original") or o
    a0 = np.array(o["anchor"], dtype=float)
    a1 = np.array(anchor, dtype=float)
    r = math.radians(rot_deg)
    c, s = math.cos(r), math.sin(r)

    def tf(x, z):
        dx, dz = x - a0[0], z - a0[2]
        # three.js rotation.y by r: (x, z) -> (x cos r + z sin r, -x sin r + z cos r)
        return [round(a1[0] + dx * c + dz * s, 3), round(a1[2] - dx * s + dz * c, 3)]

    fp = [tf(x, z) for x, z in orig["footprint"]]
    cx, cz = tf(orig["center"][0], orig["center"][2])
    dy = a1[1] - a0[1]
    return {"id": o["id"], "footprint": fp, "center": [cx, round(orig["center"][1] + dy, 3), cz],
            "yaw_deg": round(orig["yaw_deg"] + rot_deg, 2), "bottom": round(orig["bottom"] + dy, 3),
            "top": round(orig["top"] + dy, 3), "size": o["size"]}


def check(scene: dict, moves: list[dict]) -> dict:
    """{id: reason} for every move that isn't allowed (empty = all fine)."""
    u = 1.0 if scene.get("metric", True) else max(0.01, math.hypot(*[scene["room"][k] for k in ("width", "depth", "height")]) / 6)
    objs = {o["id"]: o for o in scene.get("objects", [])}
    moving = {m["id"] for m in moves}
    new = {m["id"]: posed(objs[m["id"]], m["anchor"], float(m.get("rotation_deg", 0.0))) for m in moves if m["id"] in objs}
    current = [new.get(i, o) for i, o in objs.items()]
    walls = objmod.walls_from_structure(scene.get("structure"))
    bounds = (scene.get("room") or {}).get("bounds")
    reasons = {}
    for m in moves:
        if m["id"] not in objs:
            reasons[m["id"]] = "unknown object"
            continue
        b = new[m["id"]]
        why = _check_one(b, current, walls, bounds, moving, u)
        if why:
            reasons[m["id"]] = why
    return reasons


def _check_one(b, current, walls, bounds, moving, u):
    fp = np.array(b["footprint"])
    P3 = np.column_stack([fp[:, 0], np.zeros(4), fp[:, 1]])
    for w in walls:
        if (objmod._wall_dist(P3, w) > 0.02 * u).any():
            return "Goes through the wall"
    if not walls and bounds:
        lo, hi = bounds["min"], bounds["max"]
        if (fp[:, 0] < lo[0]).any() or (fp[:, 0] > hi[0]).any() or (fp[:, 1] < lo[2]).any() or (fp[:, 1] > hi[2]).any():
            return "Outside the room"
    # standing on something
    if b["bottom"] > 0.03 * u:
        sup = None
        for s in current:
            if s["id"] == b["id"]:
                continue
            if abs(s["top"] - b["bottom"]) < 0.04 * u and objmod.point_in_poly(b["center"][0], b["center"][2], s["footprint"]):
                sup = s
                break
        if sup is None:
            return "Nothing to stand on here"
        if objmod.poly_area(b["footprint"]) > 1.3 * objmod.poly_area(sup["footprint"]):
            return f"Too big to stand on #{_num(sup['id'])}"
        if sum(objmod.point_in_poly(x, z, sup["footprint"]) for x, z in b["footprint"]) < 2:
            return f"Would hang off #{_num(sup['id'])}"
    # bumping into things
    for s in current:
        if s["id"] == b["id"]:
            continue
        if min(b["top"], s["top"]) - max(b["bottom"], s["bottom"]) <= 0.04 * u:
            continue   # one above the other (or resting on it)
        if _overlap(np.array(b["footprint"]), np.array(s["footprint"]), 0.01 * u):
            return f"Bumps into #{_num(s['id'])}"
    return None


def _num(oid):
    return int(oid.split("_")[1]) if oid.startswith("obj_") else oid


def _overlap(A, B, tol):
    """Separating-axis test for two convex footprints (x, z); touching within tol is fine."""
    for poly in (A, B):
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]])
            ln = np.linalg.norm(n)
            if ln < 1e-9:
                continue
            n /= ln
            pa, pb = A @ n, B @ n
            if pa.max() <= pb.min() + tol or pb.max() <= pa.min() + tol:
                return False
    return True


def apply(scene: dict, moves: list[dict], note: str = "move") -> dict:
    """Apply moves (already checked) to the scene: new boxes, relationships, a new revision."""
    objs = {o["id"]: o for o in scene["objects"]}
    before = []
    for m in moves:
        o = objs[m["id"]]
        before.append({"id": o["id"], "placement": copy.deepcopy(o["placement"])})
        rot = float(m.get("rotation_deg", 0.0))
        b = posed(o, m["anchor"], rot)
        o["placement"] = {"anchor": [round(float(v), 3) for v in m["anchor"]], "rotation_deg": round(rot % 360.0, 2)}
        o.update({k: b[k] for k in ("footprint", "center", "yaw_deg", "bottom", "top")})
        o["moved"] = any(abs(a - b_) > 1e-3 for a, b_ in zip(o["placement"]["anchor"], o["anchor"])) or \
            abs(((rot + 180) % 360) - 180) > 0.01
    _refresh(scene)
    edits = scene.setdefault("edits", [])
    edits.append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": note,
                  "moves": [{"id": m["id"], "anchor": m["anchor"], "rotation_deg": m.get("rotation_deg", 0.0)} for m in moves],
                  "before": before})
    scene["revision"] = f"edit_{len(edits):03d}"
    return scene


def undo(scene: dict) -> dict:
    """Step back one edit: a move, a recolour, an added or a removed object."""
    edits = scene.get("edits") or []
    if not edits:
        return scene
    last = edits.pop()
    kind = last.get("kind", "move")
    if last.get("added"):
        gone = set(last.get("added", []))
        scene["objects"] = [o for o in scene["objects"] if o["id"] not in gone]
    if kind == "delete":
        for d in sorted(last.get("deleted", []), key=lambda d: d["index"]):
            scene["objects"].insert(min(d["index"], len(scene["objects"])), d["object"])
    objs = {o["id"]: o for o in scene["objects"]}
    for b in last.get("before", []):
        o = objs.get(b["id"])
        if not o:
            continue
        if "placement" in b:
            p = b["placement"]
            nb = posed(o, p["anchor"], p["rotation_deg"])
            o["placement"] = p
            o.update({k: nb[k] for k in ("footprint", "center", "yaw_deg", "bottom", "top")})
            o["moved"] = p["anchor"] != o["anchor"] or bool(p["rotation_deg"])
        if "appearance" in b:
            _set_appearance(o, b["appearance"])
    _refresh(scene)
    scene["revision"] = f"edit_{len(edits):03d}" if edits else scene.get("capture_revision", scene["revision"])
    return scene


def reset(scene: dict) -> dict:
    """Every object back where it was scanned (added furniture: where it was first placed), in its
    own colours. One edit, so it can be undone."""
    moves = [{"id": o["id"], "anchor": o["anchor"], "rotation_deg": 0.0}
             for o in scene["objects"] if o.get("moved")]
    painted = [o for o in scene["objects"] if (o.get("appearance") or {}).get("color")]
    # scanned objects that were removed come back too
    present = {o["id"] for o in scene["objects"]}
    removed = []
    for e in scene.get("edits", []):
        for d in e.get("deleted", []):
            o = d["object"]
            if o["id"] not in present and o.get("provenance") != "inferred" and o["id"] not in [r["id"] for r in removed]:
                removed.append(copy.deepcopy(o))
    if not moves and not painted and not removed:
        return scene
    before = [{"id": o["id"], "appearance": copy.deepcopy(o.get("appearance"))} for o in painted]
    for o in painted:
        _set_appearance(o, None)
    if moves:
        apply(scene, moves, "reset")
        scene["edits"][-1]["before"] += before
    else:
        _record(scene, "reset", before)
    back = []
    for o in sorted(removed, key=lambda o: o["bottom"]):   # supports before what stands on them
        p = {"anchor": list(o["anchor"]), "rotation_deg": 0.0}
        nb = posed(o, p["anchor"], 0.0)
        o["placement"] = p
        o.update({k: nb[k] for k in ("footprint", "center", "yaw_deg", "bottom", "top")})
        o["moved"] = False
        _set_appearance(o, None)
        if not check({**scene, "objects": scene["objects"] + [o]}, [{"id": o["id"], "anchor": p["anchor"], "rotation_deg": 0.0}]):
            scene["objects"].append(o)
            back.append(o["id"])
    if back:
        scene["edits"][-1]["added"] = back
        _refresh(scene)
    return scene


def _set_appearance(o: dict, app: dict | None) -> None:
    if app and app.get("color"):
        o["appearance"] = copy.deepcopy(app)
    else:
        o.pop("appearance", None)


def _record(scene: dict, kind: str, before: list, **extra) -> None:
    _refresh(scene)
    edits = scene.setdefault("edits", [])
    edits.append({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": kind,
                  "before": before, **extra})
    scene["revision"] = f"edit_{len(edits):03d}"


def set_color(scene: dict, ids: list[str], color: str | None, note: str = "recolor") -> dict:
    """Paint objects (color "#rrggbb") or give them back their own colours (None)."""
    objs = {o["id"]: o for o in scene["objects"]}
    before, changed = [], []
    for oid in ids:
        o = objs.get(oid)
        if o is None:
            continue
        old = copy.deepcopy(o.get("appearance"))
        if (old or {}).get("color") == color or (old is None and color is None):
            continue
        before.append({"id": oid, "appearance": old})
        _set_appearance(o, {"color": color} if color else None)
        changed.append(oid)
    if changed:
        _record(scene, note, before, colors={i: color for i in changed})
    return {"changed": changed}


def add_object(scene: dict, o: dict, note: str = "add") -> None:
    scene["objects"].append(o)
    _record(scene, note, [], added=[o["id"]])


def delete_object(scene: dict, oid: str) -> str | None:
    """Remove an object (undo brings it back). Returns why it can't be removed, else None."""
    objs = scene["objects"]
    idx = next((i for i, o in enumerate(objs) if o["id"] == oid), None)
    if idx is None:
        return "unknown object"
    on_it = [r["subject"] for r in scene.get("relationships", []) if r["predicate"] == "on" and r["object"] == oid]
    if on_it:
        return f"#{', #'.join(str(_num(i)) for i in on_it)} is standing on it. Move that first."
    o = objs.pop(idx)
    _record(scene, "delete", [], deleted=[{"index": idx, "object": o}])
    return None


def next_id(scene: dict) -> str:
    nums = [_num(o["id"]) for o in scene.get("objects", []) if o["id"].startswith("obj_")]
    return f"obj_{(max(nums) + 1) if nums else 1:02d}"


def riders(scene: dict, oid: str) -> list[str]:
    """Everything standing on an object, and on those, and so on (they move with it)."""
    out: list[str] = []

    def walk(pid):
        for r in scene.get("relationships", []):
            if r["predicate"] == "on" and r["object"] == pid and r["subject"] not in out and r["subject"] != oid:
                out.append(r["subject"])
                walk(r["subject"])
    walk(oid)
    return out


def group_moves(scene: dict, oid: str, anchor, rotation_deg: float) -> list[dict]:
    """Moves for an object to `anchor` / `rotation_deg` (absolute, from how it was scanned), with
    everything standing on it carried along and turned with it (as dragging does in the viewer)."""
    objs = {o["id"]: o for o in scene["objects"]}
    p0 = objs[oid]["placement"]
    delta = float(rotation_deg) - float(p0.get("rotation_deg", 0.0))
    r = math.radians(delta)
    c, s = math.cos(r), math.sin(r)
    out = [{"id": oid, "anchor": [round(float(v), 3) for v in anchor], "rotation_deg": round(float(rotation_deg), 2)}]
    for rid in riders(scene, oid):
        p = objs[rid]["placement"]
        dx, dy, dz = (p["anchor"][k] - p0["anchor"][k] for k in range(3))
        a = [anchor[0] + dx * c + dz * s, anchor[1] + dy, anchor[2] - dx * s + dz * c]
        out.append({"id": rid, "anchor": [round(float(v), 3) for v in a],
                    "rotation_deg": round(float(p.get("rotation_deg", 0.0)) + delta, 2)})
    return out


def _refresh(scene):
    u = 1.0 if scene.get("metric", True) else max(0.01, math.hypot(*[scene["room"][k] for k in ("width", "depth", "height")]) / 6)
    walls = objmod.walls_from_structure(scene.get("structure"))
    scene["relationships"] = objmod.relationships_from_boxes(scene["objects"], walls, u)
    scene["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(scan_dir: Path) -> dict:
    return json.loads((scan_dir / "scene.json").read_text())


def export_segmented(scan_dir: Path, objs: list[dict]) -> str | None:
    """segmented.glb: the scanned room and every object as its own named node, in the current
    layout. Opens in Blender / any glTF viewer with the objects already separated."""
    import trimesh

    room = scan_dir / "room_static.glb"
    if not room.exists():
        return None
    scene = trimesh.Scene()
    for name, g in trimesh.load(str(room), force="scene").geometry.items():
        scene.add_geometry(g, node_name=f"room_{name}", geom_name=f"room_{name}")
    for o in objs:
        path = scan_dir / (o.get("model") or "")
        if not path.is_file():
            continue
        loaded = trimesh.load(str(path), force="scene") if path.suffix == ".glb" else trimesh.load(str(path))
        geoms = list(loaded.geometry.values()) if hasattr(loaded, "geometry") else [loaded]
        pl = o.get("placement") or {"anchor": o["anchor"], "rotation_deg": 0.0}
        T = trimesh.transformations.rotation_matrix(math.radians(pl["rotation_deg"]), [0, 1, 0])
        T[:3, 3] = pl["anchor"]
        name = o["id"] + (f"_{o['label']}" if o.get("label") else "")
        paint = (o.get("appearance") or {}).get("color")
        if paint:
            geoms = [_repainted(g, paint) for g in geoms]
        for k, g in enumerate(geoms):
            scene.add_geometry(g, node_name=f"{name}_{k}" if k else name, geom_name=f"{o['id']}_{k}", transform=T)
    tmp = scan_dir / "segmented.tmp.glb"
    scene.export(str(tmp))
    tmp.replace(scan_dir / "segmented.glb")
    return "segmented.glb"


def _repainted(g, color: str):
    """A copy of a mesh / point cloud in another colour, keeping its light and shade."""
    from .appearance import repaint

    g = g.copy()
    try:
        vis = getattr(g, "visual", None)
        if vis is not None and getattr(vis, "kind", None) == "vertex":
            vis.vertex_colors = repaint(np.asarray(vis.vertex_colors), color).astype(np.uint8)
        elif hasattr(g, "colors") and len(getattr(g, "colors", [])):
            g.colors = repaint(np.asarray(g.colors), color).astype(np.uint8)
    except Exception:
        log.exception("Recolour for segmented.glb failed")
    return g
