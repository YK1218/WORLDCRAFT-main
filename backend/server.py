"""WorldCraft Live backend.

Run from the project folder:
    uvicorn backend.server:app --host 0.0.0.0 --port 8000

Pages:  /          live capture (camera → keyframes → Depth Anything 3 → live preview)
        /viewer    3D viewer for finished scans
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import shutil
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import chat, config, depth_filter, geometry, llm, masking, mesh, objects, primitives, product, scene_edit, segment_sam
from .engine import create_engine
from .keyframes import KeyframeSelector
from .streaming import StreamingMap, frame_meta

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("worldcraft")

config.SCANS_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title="WorldCraft Live")

ENGINE = {"engine": None, "status": "loading", "error": None}
GPU_LOCK = threading.Lock()
SESSIONS: dict[str, "Session"] = {}


def _load_engine():
    try:
        ENGINE["engine"] = create_engine()
        ENGINE["status"] = "ready"
        e = ENGINE["engine"]
        log.info("Engine ready: %s (%s) on %s", e.name, e.model_id, e.device_name)
        _fit_to_vram(e.vram_gb)
    except Exception as exc:  # pragma: no cover - shown in the UI
        log.exception("Engine failed to load")
        ENGINE["status"] = "error"
        ENGINE["error"] = str(exc)


def _fit_to_vram(vram_gb: float | None):
    """Chunks are small (about 9 frames), so only very small GPUs need a lower resolution."""
    import os

    if vram_gb and vram_gb < 7 and "WORLDCRAFT_PREVIEW_RES" not in os.environ:
        config.PREVIEW_RES = min(config.PREVIEW_RES, 280)
        log.info("%.0f GB GPU: live chunks at %d px", vram_gb, config.PREVIEW_RES)


@app.on_event("startup")
async def _startup():
    threading.Thread(target=_load_engine, daemon=True).start()


def engine_info() -> dict:
    e = ENGINE["engine"]
    return {
        "status": ENGINE["status"],
        "error": ENGINE["error"],
        "engine": e.name if e else None,
        "model": e.model_id if e else config.MODEL_ID,
        "device": e.device_name if e else None,
        "metric": bool(e.metric) if e else None,
        "assistant": f"built-in parser + {llm.model_name()}" if llm.available() else "built-in parser",
    }


class Session:
    def __init__(self, sid: str):
        self.id = sid
        self.dir = config.SCANS_DIR / sid
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        self.selector = KeyframeSelector()
        self.keyframes: list[Path] = sorted((self.dir / "frames").glob("*.jpg"))
        self.sockets: set[WebSocket] = set()
        self.task: asyncio.Task | None = None
        self.version = 0
        self.map: StreamingMap | None = None
        self.verdicts: deque[str] = deque(maxlen=12)
        self.state = "capturing"  # capturing | building | done
        self.created = (_read_json(self.dir / "scene.json") or {}).get("created") or \
            datetime.now(timezone.utc).isoformat(timespec="seconds")
        cap = _read_json(self.dir / "capture.json") or {}
        self.mode = cap.get("mode", "full")      # full = walk around | quick = sweep from one spot
        self.spot = cap.get("spot")              # quick: "middle" or "corner"
        self.pending_meta: dict | None = None    # sensor data for the next frame (quick)

    def set_mode(self, mode: str, spot: str | None):
        self.mode = mode if mode in ("quick", "photos") else "full"
        self.spot = (spot if spot in ("middle", "corner") else "middle") if self.mode == "quick" else None
        geometry.write_json(self.dir / "capture.json", {"mode": self.mode, "spot": self.spot})

    async def broadcast(self, msg: dict):
        dead = []
        for ws in self.sockets:
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.sockets.discard(ws)

    def add_keyframe(self, jpeg: bytes, meta: dict | None = None) -> Path:
        path = self.dir / "frames" / f"{len(self.keyframes):04d}.jpg"
        path.write_bytes(jpeg)
        if meta:
            geometry.write_json(path.with_suffix(".json"), meta)
        self.keyframes.append(path)
        if len(self.keyframes) == 1:
            shutil.copyfile(path, self.dir / "thumb.jpg")
        return path

    def ensure_map(self) -> StreamingMap:
        if self.map is None:
            engine = ENGINE["engine"]
            cpu = getattr(getattr(engine, "device", None), "type", None) == "cpu"
            res = min(config.PREVIEW_RES, config.CPU_RES) if cpu else config.PREVIEW_RES
            self.map = StreamingMap(engine, res, chunk_new=config.PREVIEW_EVERY,
                                    overlap=config.CHUNK_OVERLAP, anchors=config.CHUNK_ANCHORS,
                                    stitch_tol=config.STITCH_TOL)
        return self.map

    def pending(self) -> int:
        if self.map is None:
            return len(self.keyframes)
        return len(self.map.todo(self.keyframes))

    def maybe_update(self):
        if self.state != "capturing" or ENGINE["status"] != "ready":
            return
        engine = ENGINE["engine"]
        if (config.CPU_DEFERRED and engine and engine.name == "da3"
                and getattr(getattr(engine, "device", None), "type", None) == "cpu"):
            # Low-power laptops should keep capturing. Reconstruction runs after Build.
            return
        if self.task and not self.task.done():
            return
        first = self.map is None or not self.map.frames
        need = config.MIN_FRAMES + 1 if first else config.PREVIEW_EVERY
        if self.pending() >= need:
            self.task = asyncio.create_task(self.update())

    def quality(self) -> dict:
        v = list(self.verdicts)
        return {"lost": bool(self.map and self.map.last_status == "lost"),
                "blurry_rate": (v.count("blurry") / len(v)) if v else 0.0}

    async def update(self):
        await self.broadcast({"type": "recon_start", "kind": "preview", "pending": self.pending(),
                              "keyframes": len(self.keyframes)})
        try:
            summary = await asyncio.to_thread(run_update, self)
        except Exception as exc:
            log.exception("Live update failed")
            await self.broadcast({"type": "error", "message": f"3D update failed: {exc}"})
            return
        if summary:
            self.version += 1
            await self.broadcast({"type": "recon_done", "kind": "preview", "version": self.version, **summary})
        self.maybe_update()

    async def build_final(self):
        if self.state == "building":
            return
        if len(self.keyframes) < config.MIN_FRAMES:
            await self.broadcast({"type": "error", "message": f"Need at least {config.MIN_FRAMES} keyframes. Move the camera around the room a bit more."})
            return
        self.state = "building"
        if self.task and not self.task.done():
            await self.task
        await self.broadcast({"type": "recon_start", "kind": "final", "pending": self.pending(),
                              "keyframes": len(self.keyframes)})
        try:
            summary = await asyncio.to_thread(run_final, self)
        except Exception as exc:
            log.exception("Final build failed")
            self.state = "capturing"
            await self.broadcast({"type": "error", "message": f"Build failed: {exc}"})
            return
        self.version += 1
        self.state = "done"
        await self.broadcast({"type": "recon_done", "kind": "final", "version": self.version, **summary})


def _preview_payload(sess: Session, info: dict | None) -> dict:
    m = sess.map
    pts, cols = m.points_room(max_points=config.PREVIEW_MAX_POINTS)
    if len(pts) < 50:
        return {}
    geometry.write_ply(sess.dir / "preview.ply", pts, cols)
    room = geometry.room_summary(pts, m.metric, m.floor_found)
    cov = m.grid.summarize(sess.quality(), single_spot=sess.mode == "quick") if m.grid is not None else {}
    v = int(time.time() * 1000)
    return {
        "mode": sess.mode,
        "spot": sess.spot,
        **_sweep_frame(m),
        "points": int(len(pts)),
        "frames_in_map": len(m.frames),
        "keyframes": len(sess.keyframes),
        "skipped": len(m.skipped),
        "status": m.last_status,
        "chunk": info or {},
        "seconds": (info or {}).get("seconds"),
        "room": room,
        "metric": m.metric,
        "map_locked": m.locked,
        "cameras": m.cameras_room(),
        "coverage": cov,
        "ply_url": f"/scans/{sess.id}/preview.ply?v={v}",
        "viewer_url": f"/viewer?scan={sess.id}",
    }


def _sweep_frame(m: StreamingMap) -> dict:
    """Quick scan: how the phone's sweep directions line up with the room frame, so the phone can
    draw the map with "up" = the direction it faced at the start (heading_offset = room yaw of that
    direction), and where the person is standing (spot_xz)."""
    if m.T is None:
        return {}
    sins, coss, xz = [], [], []
    for f in m.frames.values():
        meta = frame_meta(f.path)
        M = m.T @ f.c2w
        xz.append((M[0, 3], M[2, 3]))
        if not meta or meta.get("yaw") is None:
            continue
        fwd = M[:3, 2]
        if math.hypot(fwd[0], fwd[2]) < 0.2:
            continue
        d = math.atan2(fwd[0], -fwd[2]) - math.radians(float(meta["yaw"]))
        sins.append(math.sin(d))
        coss.append(math.cos(d))
    out = {}
    if sins:
        out["heading_offset"] = round(math.degrees(math.atan2(np.mean(sins), np.mean(coss))) % 360.0, 2)
        out["spot_xz"] = [round(float(v), 3) for v in np.mean(xz, axis=0)]
    return out


def run_update(sess: Session) -> dict | None:
    """Add the next chunk of keyframes to the live map and summarise coverage."""
    m = sess.ensure_map()
    info = m.step(sess.keyframes, GPU_LOCK)
    if info is None or m.T is None:
        return None
    payload = _preview_payload(sess, info)
    if payload:
        _write_meta(sess, payload, final=False)
    return payload or None


def _one_pass_map(sess: Session) -> StreamingMap | None:
    """Quick scan: every keyframe through Depth Anything 3 together, in one consistent pass
    (no stitching, so a full turn closes on itself)."""
    eng = ENGINE["engine"]
    paths = list(sess.keyframes)
    cpu = getattr(getattr(eng, "device", None), "type", None) == "cpu"
    max_frames = config.CPU_MAX_FRAMES if cpu else config.QUICK_MAX_FRAMES
    process_res = min(config.QUICK_RES, config.CPU_RES) if cpu else config.QUICK_RES
    if len(paths) > max_frames:
        keep = np.unique(np.linspace(0, len(paths) - 1, max_frames).round().astype(int))
        paths = [paths[i] for i in keep]
    images = [Image.open(p).convert("RGB") for p in paths]
    log.info("One-pass reconstruction of %d frames at %d px%s", len(paths), process_res,
             " on CPU" if cpu else "")
    with GPU_LOCK:
        rec = eng.run(images, process_res, view_ids=[int(p.stem) for p in paths],
                      meta=[frame_meta(p) for p in paths])
    preview_res = min(config.PREVIEW_RES, config.CPU_RES) if cpu else config.PREVIEW_RES
    m = StreamingMap(eng, preview_res, chunk_new=config.PREVIEW_EVERY, overlap=config.CHUNK_OVERLAP,
                     anchors=config.CHUNK_ANCHORS, stitch_tol=config.STITCH_TOL)
    m.load_all(paths, rec)
    return m if m.T is not None and len(m.frames) >= config.MIN_FRAMES else None


def run_final(sess: Session) -> dict:
    """Bring every keyframe into the map, then fuse all of them into the final model."""
    t0 = time.time()
    m, method = None, "stitched"
    # One pass over (up to QUICK_MAX_FRAMES) keyframes together gives globally consistent camera
    # poses: no doubled chairs from small stitching errors. Walk-around scans get it too.
    cpu = getattr(getattr(ENGINE["engine"], "device", None), "type", None) == "cpu"
    one_pass = sess.mode in ("quick", "photos") or (config.FINAL_ONE_PASS and not cpu)
    if one_pass:
        try:
            m = _one_pass_map(sess)
            method = "one pass"
        except Exception as exc:  # e.g. out of GPU memory even at the lowest resolution
            log.warning("One-pass reconstruction failed (%s); using the live map instead", exc)
            m = None
        if m is not None:
            sess.map = m
    if m is None:
        method = "stitched"
        m = sess.ensure_map()
        while m.todo(sess.keyframes):
            if m.step(sess.keyframes, GPU_LOCK) is None:
                break
    if m.T is None or len(m.frames) < config.MIN_FRAMES:
        raise RuntimeError("Not enough of the room was captured to build a model. Scan a bit more, slowly.")
    t_map = time.time() - t0

    # drop smeared edge pixels and anything the photos disagree about (people walking, glass)
    # people and glass out of every photo (they become ghosts and mirror-rooms otherwise)
    masks = {}
    try:
        masker = masking.load_masker(ENGINE["engine"])
        if masker is not None:
            masks = masking.mask_frames([m.frames[i] for i in m.order()], masker,
                                        ENGINE["engine"].name != "mock", GPU_LOCK)
    except Exception:
        log.exception("Masking failed; continuing without it")

    filt = {}
    if config.DEPTH_FILTER:
        try:
            filt = depth_filter.clean_frames([m.frames[i] for i in m.order()], 1.0 if m.metric else m.unit)
        except Exception:
            log.exception("Depth clean-up failed; using the raw depth")

    rec = m.as_recon()
    stride = 1 if len(m.frames) <= 40 else 2
    pts, cols = geometry.build_points(rec, max_points=config.FINAL_MAX_POINTS, pixel_stride=stride)
    pts = geometry.transform(m.T, pts)
    cams = m.cameras_room()
    room = geometry.room_summary(pts, m.metric, m.floor_found)
    geometry.write_ply(sess.dir / "points.ply", pts, cols)
    geometry.write_glb(sess.dir / "scene.glb", pts, cols, cams)
    files = {"preview": "preview.ply", "points": "points.ply", "glb": "scene.glb"}

    mesh_info = None
    fused = fill = None
    t_mesh = time.time()
    try:
        fused = mesh.fuse(rec, m.T, pts, m.metric, geometry.conf_threshold(rec, 15.0),
                          min_voxel_m=config.QUICK_MESH_VOXEL if sess.mode == "quick" else 0.025)
        if fused is not None:
            fill, fill_area = mesh.floor_fill(fused) if m.floor_found else (None, 0.0)
            mesh.write_mesh_glb(sess.dir / "mesh.glb", fused, fill)
            files["mesh"] = "mesh.glb"
            mesh_info = {"vertices": int(len(fused.vertices)), "faces": int(len(fused.faces)),
                         "estimated_floor": round(fill_area, 2), "seconds": round(time.time() - t_mesh, 1)}
    except ImportError as exc:
        log.warning("Mesh skipped (%s). pip install scikit-image to get a solid mesh.", exc)
    except Exception:
        log.exception("Mesh fusion failed; the point cloud is still saved")

    # objects: one box per thing + its best photo, for a vision model to name
    t_obj = time.time()
    seg = {"objects": [], "relationships": [], "structure": {}}
    sam_info = {"method": "geometry only"}
    unit = 1.0 if m.metric else m.unit
    use_original = ENGINE["engine"].name != "mock"
    try:
        ref = np.mean([[c["position"][0], c["position"][2]] for c in cams], axis=0) if cams else (0.0, 0.0)
        seg = objects.segment(pts, cols, unit, m.floor_found, voxel_m=config.OBJECT_VOXEL,
                              min_size_m=config.OBJECT_MIN_SIZE, ref_xz=tuple(ref))
        objects.attach_views(seg, [m.frames[i] for i in m.order()], m.T, sess.dir / "objects", unit,
                             use_original=use_original)
        # SAM: exact outlines in the photos, lifted back to 3D; splits things that touch
        segmenter = segment_sam.load_segmenter(ENGINE["engine"])
        if segmenter is not None and seg["objects"]:
            sam_info = segment_sam.refine(seg, dict(m.frames), m.T, sess.dir / "objects", segmenter,
                                          use_original, GPU_LOCK, config.OBJECT_MIN_SIZE)
            seg["relationships"] = objects.relationships_from_boxes(seg["objects"], seg.get("_walls", []), unit)
        sheet = objects.make_sheet(seg["objects"], sess.dir)
        if sheet:
            seg["sheet"] = sheet
            files["objects_sheet"] = sheet
        # every object its own movable model; the room without them
        split = scene_edit.split_scene(sess.dir, seg, fused, fill)
        if split.get("room"):
            files["room_static"] = split["room"]
        # the same room as simple geometric shapes (boxes, cylinders, wall slabs)
        seg["blockout"] = primitives.build(seg, pts, cols, unit)
        primitives.export_glb(sess.dir / "blockout.glb", seg["blockout"], seg["objects"])
        files["blockout"] = "blockout.glb"
        if scene_edit.export_segmented(sess.dir, seg["objects"]):
            files["segmented"] = "segmented.glb"
    except Exception:
        log.exception("Object separation failed; the room model is still saved")
    for k in [k for k in seg if k.startswith("_")]:
        seg.pop(k)
    t_obj = time.time() - t_obj

    cov = m.grid.summarize(sess.quality(), single_spot=sess.mode == "quick") if m.grid is not None else {}
    pp = _preview_payload(sess, None)
    v = int(time.time() * 1000)
    summary = {
        **pp,
        "points": int(len(pts)),
        "room": room,
        "cameras": cams,
        "coverage": cov,
        "mesh": mesh_info,
        "files": files,
        "method": method,
        "segmentation": sam_info,
        "depth_filter": filt,
        "masks": masks,
        "objects": seg["objects"],
        "relationships": seg["relationships"],
        "structure": seg["structure"],
        "blockout": seg.get("blockout"),
        "sheet_url": f"/scans/{sess.id}/{seg['sheet']}?v={v}" if seg.get("sheet") else None,
        "seconds": round(time.time() - t0, 1),
        "timing": {"map_s": round(t_map, 1), "objects_s": round(t_obj, 1), "total_s": round(time.time() - t0, 1)},
        "mesh_url": f"/scans/{sess.id}/mesh.glb?v={v}" if "mesh" in files else None,
        "ply_url": f"/scans/{sess.id}/points.ply?v={v}",
        "viewer_url": f"/viewer?scan={sess.id}",
    }
    _write_meta(sess, summary, final=True)
    return summary


def _write_meta(sess: Session, s: dict, final: bool):
    """scene.json, following the WORLDCRAFT scene contract (README §8) where it applies."""
    old = _read_json(sess.dir / "scene.json") or {}
    engine = ENGINE["engine"]
    m = sess.map
    files = s.get("files") or {**{k: v for k, v in old.get("files", {}).items() if k != "preview"}, "preview": "preview.ply"}
    cov = s.get("coverage") or {}
    meta = {
        "scene_id": sess.id,
        "id": sess.id,
        "revision": f"capture_{sess.version + 1:03d}",
        "branch": "main",
        "units": "metres" if m.metric else "relative",
        "coordinate_system": "right-handed-y-up",
        "origin": "floor under the first camera position; -z is the direction the scan started facing",
        "created": sess.created,
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "final": final or old.get("final", False),
        "engine": engine.name,
        "model": engine.model_id,
        "metric": m.metric,
        "frames_used": len(m.frames),
        "keyframes": len(sess.keyframes),
        "skipped_frames": len(m.skipped),
        "points": s.get("points"),
        "room": s.get("room"),
        "capture": {"mode": sess.mode, "spot": sess.spot,
                    "reconstruction": s.get("method") or (old.get("capture") or {}).get("reconstruction")},
        "objects": s["objects"] if final and "objects" in s else old.get("objects", []),
        "relationships": s["relationships"] if final and "relationships" in s else old.get("relationships", []),
        "constraints": old.get("constraints", []),
        "structure": s["structure"] if final and "structure" in s else old.get("structure", {}),
        "segmentation": s.get("segmentation") if final else old.get("segmentation"),
        "masks": s.get("masks") if final else old.get("masks"),
        "depth_filter": s.get("depth_filter") if final else old.get("depth_filter"),
        "blockout": s.get("blockout") if final else old.get("blockout"),
        "edits": [] if final else old.get("edits", []),
        "cameras": s.get("cameras", []),
        "coverage": cov,
        "provenance": {
            "geometry_source": "depth_anything_3 multi-view depth, fused (TSDF)" if final else "depth_anything_3 live preview",
            "observed_surface_voxels": cov.get("surface_good", 0) + cov.get("surface_weak", 0),
            "low_confidence_surface_voxels": cov.get("surface_weak", 0),
            "unscanned_frontier_voxels": cov.get("frontier", 0),
            "inferred": ([{"what": "floor", "area": (s.get("mesh") or {}).get("estimated_floor", 0.0),
                           "method": "flat fill under/behind furniture, coloured from nearby floor",
                           "mesh_node": "estimated_floor"}] if final and s.get("mesh") else [])
                        + [{"what": f"{o['id']} bottom", "method": "extended to the floor; only its top was seen"}
                           for o in (s.get("objects") or []) if o.get("inferred")],
        },
        "mesh": s.get("mesh") if final else old.get("mesh"),
        "files": files,
        "timing": s.get("timing", {}),
    }
    geometry.write_json(sess.dir / "scene.json", meta)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _session(sid: str) -> Session:
    if not sid.replace("-", "").isalnum():
        raise HTTPException(400, "bad scan id")
    if sid not in SESSIONS:
        if not (config.SCANS_DIR / sid).is_dir():
            raise HTTPException(404, "scan not found")
        SESSIONS[sid] = Session(sid)
    return SESSIONS[sid]


# ------------------------------------------------------------------ HTTP API

@app.get("/api/health")
async def health():
    return engine_info()


@app.post("/api/scans")
async def create_scan(mode: str | None = None):
    sid = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    (config.SCANS_DIR / sid).mkdir(parents=True, exist_ok=True)
    SESSIONS[sid] = Session(sid)
    if mode:
        SESSIONS[sid].set_mode(mode, None)
    return {"id": sid}


@app.post("/api/scans/{sid}/photos")
async def add_photo(sid: str, request: Request):
    """One photo as the raw request body (JPEG / PNG / WebP). Upright, resized, stored as a keyframe."""
    import io
    from PIL import ImageOps

    sess = _session(sid)
    if sess.state == "building":
        raise HTTPException(409, "This scan is being built.")
    if len(sess.keyframes) >= config.MAX_KEYFRAMES:
        raise HTTPException(400, "Too many photos.")
    data = await request.body()
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        raise HTTPException(400, "Not an image this server can read (use JPEG or PNG).")
    img.thumbnail((config.PHOTO_MAX_SIDE, config.PHOTO_MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    sess.add_keyframe(buf.getvalue())
    return {"keyframes": len(sess.keyframes), "size": list(img.size)}


@app.post("/api/scans/{sid}/build")
async def build_scan(sid: str):
    """Build the final model (same as the Build button). Waits until it is done."""
    sess = _session(sid)
    result = {}

    async def grab(msg):
        result.update(msg)
    sock = _Collector(grab)
    sess.sockets.add(sock)
    try:
        await sess.build_final()
    finally:
        sess.sockets.discard(sock)
    if result.get("type") == "error":
        raise HTTPException(400, result.get("message", "Build failed"))
    return {k: v for k, v in result.items() if k in ("room", "objects", "frames_in_map", "seconds", "viewer_url", "method",
                                                      "masks", "depth_filter", "segmentation")}


class _Collector:
    """Stands in for a WebSocket so an HTTP request can wait for the build's last message."""
    def __init__(self, fn):
        self.fn = fn

    async def send_json(self, msg):
        if msg.get("type") in ("recon_done", "error") and msg.get("kind", "final") == "final":
            await self.fn(msg)


@app.get("/api/scans")
async def list_scans():
    out = []
    for d in sorted(config.SCANS_DIR.iterdir(), reverse=True):
        meta = _read_json(d / "scene.json") if d.is_dir() else None
        if not meta:
            continue
        out.append({
            "id": meta["id"], "created": meta.get("created"), "final": meta.get("final", False),
            "points": meta.get("points"), "room": meta.get("room"), "metric": meta.get("metric"),
            "thumb": f"/scans/{meta['id']}/thumb.jpg" if (d / "thumb.jpg").exists() else None,
        })
    return out


@app.get("/api/scans/{sid}")
async def get_scan(sid: str):
    _session(sid)
    meta = _read_json(config.SCANS_DIR / sid / "scene.json")
    if not meta:
        raise HTTPException(404, "This scan has no model yet.")
    return meta


# ------------------------------------------------------------------ moving objects

def _edit(sid: str, fn):
    sess = _session(sid)
    if sess.state == "building":
        raise HTTPException(409, "This scan is still being built.")
    path = sess.dir / "scene.json"
    scene = _read_json(path)
    if not scene or not scene.get("objects") or "placement" not in scene["objects"][0]:
        raise HTTPException(404, "This scan has no movable objects. Build it with this version first.")
    out = fn(scene)
    geometry.write_json(path, scene)
    if scene.get("blockout") and out.get("ok") and "objects" in out and out.get("changed", True):
        try:   # keep the shapes export in step with the current layout
            primitives.export_glb(sess.dir / "blockout.glb", scene["blockout"], scene["objects"])
            scene_edit.export_segmented(sess.dir, scene["objects"])
        except Exception:
            log.exception("blockout.glb export failed")
    return out


@app.post("/api/scans/{sid}/moves")
async def move_objects(sid: str, body: dict):
    """body: {"moves": [{"id": "obj_03", "anchor": [x, y, z], "rotation_deg": 90}], "check_only": false}.
    Every move is checked (inside the room, standing on something, not bumping into anything);
    nothing is changed unless all of them are allowed."""
    moves = body.get("moves") or []

    def fn(scene):
        reasons = scene_edit.check(scene, moves)
        if reasons or body.get("check_only"):
            return {"ok": not reasons, "reasons": reasons}
        scene_edit.apply(scene, moves)
        return {"ok": True, "reasons": {}, "revision": scene["revision"], "objects": scene["objects"],
                "relationships": scene["relationships"]}

    if body.get("check_only"):
        sess = _session(sid)
        scene = _read_json(sess.dir / "scene.json") or {}
        r = scene_edit.check(scene, moves)
        return {"ok": not r, "reasons": r}
    return _edit(sid, fn)


@app.post("/api/scans/{sid}/undo")
async def undo_move(sid: str):
    return _edit(sid, lambda sc: {"ok": True, **_objs(scene_edit.undo(sc))})


@app.post("/api/scans/{sid}/reset")
async def reset_moves(sid: str):
    return _edit(sid, lambda sc: {"ok": True, **_objs(scene_edit.reset(sc))})


@app.post("/api/scans/{sid}/appearance")
async def set_appearance(sid: str, body: dict):
    """body: {"id": "obj_03"} or {"ids": [...]}, "color": "#rrggbb" (null = back to the scanned colours).
    Undoable like a move."""
    import re as _re

    ids = body.get("ids") or ([body["id"]] if body.get("id") else [])
    color = (body.get("color") or "").strip().lower() or None
    if color and not _re.match(r"^#[0-9a-f]{6}$", color):
        raise HTTPException(400, "color must be #rrggbb")

    def fn(scene):
        res = scene_edit.set_color(scene, ids, color, "recolor")
        return {"ok": True, "changed": bool(res["changed"]), **_objs(scene)}
    return _edit(sid, fn)


@app.post("/api/scans/{sid}/remove")
async def remove_object(sid: str, body: dict):
    """body: {"id": "obj_16"}. Undo brings it back. Refused while something stands on it."""
    def fn(scene):
        why = scene_edit.delete_object(scene, body.get("id", ""))
        return {"ok": not why, "reasons": {body.get("id"): why} if why else {}, **_objs(scene)}
    return _edit(sid, fn)


@app.post("/api/scans/{sid}/chat")
async def chat_message(sid: str, body: dict):
    """body: {"message": "make the bed navy", "selected": "obj_02" | null, "camera": {"forward": [x, y, z]}}.
    Returns {"reply", "changed", "focus", "open_upload", "source"} plus the scene's objects."""
    msg = (body.get("message") or "").strip()[:500]
    if not msg:
        raise HTTPException(400, "empty message")

    def fn(scene):
        r = chat.handle(scene, sid, msg, body.get("selected"), body.get("camera"), llm)
        return {"ok": True, **r, **_objs(scene)}
    return await asyncio.to_thread(_edit, sid, fn)


@app.post("/api/scans/{sid}/products")
async def add_product(sid: str, request: Request, name: str | None = None, kind: str | None = None,
                      w: float | None = None, d: float | None = None, h: float | None = None):
    """A product photo or screenshot as the raw request body (JPEG / PNG / WebP). Optional: name, kind
    (chair, sofa, table, … see backend/product.py), and the real size in cm (w = width, d = depth,
    h = height). Cuts the product out, builds a 3D model at that size and places it where it fits."""
    data = await request.body()
    if not data:
        raise HTTPException(400, "Send the image as the request body.")
    if len(data) > config.PRODUCT_MAX_MB * 1024 * 1024:
        raise HTTPException(413, f"Image larger than {config.PRODUCT_MAX_MB:g} MB.")
    sess = _session(sid)
    engine = ENGINE["engine"]
    seg = None
    if engine is not None and engine.name != "mock":
        try:
            seg = await asyncio.to_thread(segment_sam.load_segmenter, engine)
        except Exception:
            log.exception("SAM not loaded for the product photo")
    guess = llm.estimate_product if llm.available() else None

    def fn(scene):
        try:
            info = product.add_from_photo(scene, sess.dir, data, name, kind, (w, d, h), engine, seg, GPU_LOCK, guess)
        except product.PlaceError as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "product": info, **_objs(scene)}
    out = await asyncio.to_thread(_edit, sid, fn)
    if not out.get("ok"):
        raise HTTPException(422, out.get("error", "Couldn't add it."))
    return out


def _objs(scene):
    return {"revision": scene["revision"], "objects": scene["objects"], "relationships": scene["relationships"],
            "edits": len(scene.get("edits", []))}


@app.delete("/api/scans/{sid}")
async def delete_scan(sid: str):
    sess = _session(sid)
    if sess.task and not sess.task.done():
        raise HTTPException(409, "This scan is still being built.")
    shutil.rmtree(sess.dir, ignore_errors=True)
    SESSIONS.pop(sid, None)
    return {"deleted": sid}


# ------------------------------------------------------------------ live stream

@app.websocket("/ws/scans/{sid}")
async def stream(ws: WebSocket, sid: str):
    await ws.accept()
    try:
        sess = _session(sid)
    except HTTPException as exc:
        await ws.send_json({"type": "error", "message": exc.detail})
        await ws.close()
        return
    sess.sockets.add(ws)
    await ws.send_json({"type": "hello", "scan": sid, "keyframes": len(sess.keyframes), "state": sess.state,
                        "mode": sess.mode, "spot": sess.spot, **engine_info()})
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            data = msg.get("bytes")
            if data:
                if sess.state != "capturing":
                    continue
                if len(sess.keyframes) >= config.MAX_KEYFRAMES:
                    await ws.send_json({"type": "frame", "accepted": False, "reason": "full", "keyframes": len(sess.keyframes)})
                    continue
                if sess.mode == "quick":
                    # The phone already chose this frame from its motion sensors; just check it's sharp.
                    meta, sess.pending_meta = sess.pending_meta or {}, None
                    verdict = await asyncio.to_thread(sess.selector.check_sharp, data)
                    sess.verdicts.append("ok" if verdict["accepted"] else verdict.get("reason", ""))
                    if verdict["accepted"]:
                        sess.add_keyframe(data, {k: meta.get(k) for k in ("yaw", "pitch", "ring", "bin")} | {"spot": sess.spot})
                    await ws.send_json({"type": "frame", **verdict, "keyframes": len(sess.keyframes), "shot": meta.get("shot")})
                    if verdict["accepted"] and config.QUICK_LIVE:
                        sess.maybe_update()
                    continue
                verdict = await asyncio.to_thread(sess.selector.consider, data)
                sess.verdicts.append("ok" if verdict["accepted"] else verdict.get("reason", ""))
                if verdict["accepted"]:
                    sess.add_keyframe(data)
                await ws.send_json({"type": "frame", **verdict, "keyframes": len(sess.keyframes)})
                if verdict["accepted"]:
                    sess.maybe_update()
                continue
            text = msg.get("text")
            if text:
                cmd = json.loads(text)
                if cmd.get("type") == "start":
                    sess.set_mode(cmd.get("mode", "full"), cmd.get("spot"))
                    await ws.send_json({"type": "mode", "mode": sess.mode, "spot": sess.spot})
                elif cmd.get("type") == "shot":
                    sess.pending_meta = {k: cmd.get(k) for k in ("shot", "yaw", "pitch", "ring", "bin")}
                elif cmd.get("type") == "build":
                    await sess.build_final()
                elif cmd.get("type") == "resume":
                    if sess.state == "done":
                        sess.state = "capturing"
                        sess.maybe_update()
                elif cmd.get("type") == "ping":
                    await ws.send_json({"type": "pong", **engine_info()})
    except WebSocketDisconnect:
        pass
    finally:
        sess.sockets.discard(ws)


# ------------------------------------------------------------------ pages & files

app.mount("/scans", StaticFiles(directory=config.SCANS_DIR), name="scans")
app.mount("/static", StaticFiles(directory=config.WEB_DIR), name="static")


@app.get("/")
async def capture_page():
    return FileResponse(config.WEB_DIR / "index.html")


@app.get("/viewer")
async def viewer_page():
    return FileResponse(config.WEB_DIR / "viewer.html")


@app.exception_handler(404)
async def not_found(request, exc):
    detail = getattr(exc, "detail", "Not found")
    return JSONResponse({"detail": detail}, status_code=404)
