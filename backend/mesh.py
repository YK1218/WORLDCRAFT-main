"""Fuse depth maps into a solid, coloured mesh (TSDF + marching cubes).

Points alone leave see-through gaps; fusing every view's depth into one signed-distance
volume closes small holes and gives a surface you can walk around in the viewer.
Pure numpy + scikit-image, so it installs anywhere (no Open3D needed).
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from . import planes as planes_mod

log = logging.getLogger("worldcraft.mesh")


def _hom(ext: np.ndarray) -> np.ndarray:
    out = np.tile(np.eye(4), (ext.shape[0], 1, 1))
    out[:, :3, :4] = ext[:, :3, :4]
    return out


def fuse(rec, T: np.ndarray, points: np.ndarray, metric: bool, conf_thr: float | None,
         max_voxels: int = 6_000_000, min_voxel_m: float = 0.025):
    """Returns a trimesh.Trimesh in the aligned room frame, or None."""
    from skimage.measure import marching_cubes
    import trimesh

    t0 = time.time()
    lo = np.percentile(points, 0.3, axis=0)
    hi = np.percentile(points, 99.7, axis=0)
    pad = 0.015 * float(np.linalg.norm(hi - lo))
    lo, hi = lo - pad, hi + pad
    size = hi - lo
    voxel = float(np.cbrt(np.prod(size) / max_voxels))
    if metric:
        voxel = max(voxel, min_voxel_m)
    else:
        voxel = max(voxel, float(np.linalg.norm(size)) / 600.0)
    dims = np.ceil(size / voxel).astype(int) + 1
    trunc = 4.0 * voxel
    nvox = int(np.prod(dims))
    log.info("TSDF grid %s (%d voxels, %.3f per voxel)", dims.tolist(), nvox, voxel)

    tsdf = np.ones(nvox, np.float32)
    weight = np.zeros(nvox, np.float32)
    color = np.zeros((nvox, 3), np.float32)
    cweight = np.zeros(nvox, np.float32)   # colour comes mostly from the closest, most head-on views

    # Voxel centres, generated in slabs along x to bound memory.
    ys = lo[1] + np.arange(dims[1]) * voxel
    zs = lo[2] + np.arange(dims[2]) * voxel
    YY, ZZ = np.meshgrid(ys, zs, indexing="ij")
    yz = np.stack([YY.ravel(), ZZ.ravel()], 1)
    slab = dims[1] * dims[2]

    w2c = np.linalg.inv(T @ np.linalg.inv(_hom(rec.extrinsics)))  # world (aligned) -> camera
    N, H, W = rec.depth.shape
    depths = []
    for i in range(N):
        d = rec.depth[i].copy()
        bad = ~np.isfinite(d) | (d <= 0)
        if rec.conf is not None and conf_thr is not None:
            bad |= rec.conf[i] < conf_thr
        if rec.sky is not None:
            bad |= rec.sky[i]
        d[bad] = 0
        depths.append(d)

    xs_per_chunk = max(1, int(2_000_000 // slab))
    for x0 in range(0, dims[0], xs_per_chunk):
        x1 = min(dims[0], x0 + xs_per_chunk)
        xs = lo[0] + np.arange(x0, x1) * voxel
        P = np.concatenate([np.column_stack([np.full(len(yz), xv), yz]) for xv in xs]).astype(np.float32)
        base = x0 * slab
        sl = slice(base, base + len(P))
        t_s, w_s, c_s, cw_s = tsdf[sl], weight[sl], color[sl], cweight[sl]
        for i in range(N):
            R = w2c[i, :3, :3].astype(np.float32)
            t = w2c[i, :3, 3].astype(np.float32)
            pc = P @ R.T + t
            zc = pc[:, 2]
            K = rec.intrinsics[i]
            with np.errstate(divide="ignore", invalid="ignore"):
                u = np.round(K[0, 0] * pc[:, 0] / zc + K[0, 2]).astype(np.int64)
                v = np.round(K[1, 1] * pc[:, 1] / zc + K[1, 2]).astype(np.int64)
            ok = (zc > 1e-3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            idx = np.flatnonzero(ok)
            if idx.size == 0:
                continue
            dm = depths[i][v[idx], u[idx]]
            sdf = dm - zc[idx]
            keep = (dm > 0) & (sdf > -trunc)
            idx, sdf = idx[keep], sdf[keep]
            if idx.size == 0:
                continue
            vals = np.minimum(1.0, sdf / trunc)
            w_old = w_s[idx]
            w_new = w_old + 1.0
            t_s[idx] = (t_s[idx] * w_old + vals) / w_new
            # colour only from views that see the surface itself
            near = np.abs(sdf) < trunc
            ci = idx[near]
            if ci.size:
                rgb = rec.images[i][v[ci], u[ci]].astype(np.float32)
                # sharper colours: a view twice as close counts 8x as much (averaging many far,
                # slightly misaligned views is what makes scanned colours look smeared)
                zc_n = zc[ci]
                wn = (1.0 / np.maximum(zc_n, 0.1 * voxel)) ** 3
                wo = cw_s[ci]
                c_s[ci] = (c_s[ci] * wo[:, None] + rgb * wn[:, None]) / (wo + wn)[:, None]
                cw_s[ci] = wo + wn
            w_s[idx] = w_new
        tsdf[sl], weight[sl], color[sl], cweight[sl] = t_s, w_s, c_s, cw_s

    vol = tsdf.reshape(dims)
    observed = weight.reshape(dims) > 0
    if not (vol[observed] < 0).any():
        log.warning("TSDF has no surface crossings")
        return None
    verts, faces, _, _ = marching_cubes(vol, level=0.0, mask=observed, allow_degenerate=False)
    if len(faces) == 0:
        return None
    vi = np.clip(np.round(verts).astype(int), 0, dims - 1)
    flat = (vi[:, 0] * dims[1] + vi[:, 1]) * dims[2] + vi[:, 2]
    vcol = np.clip(color[flat], 0, 255).astype(np.uint8)
    verts = (lo + verts * voxel).astype(np.float32)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces,
                           vertex_colors=np.column_stack([vcol, np.full(len(vcol), 255, np.uint8)]), process=False)
    mesh = _drop_specks(mesh, min_faces=max(60, len(mesh.faces) // 4000))
    unit = 1.0 if metric else float(np.linalg.norm(size)) / 6.0
    try:
        refine_surface(mesh, voxel, unit)
    except Exception as exc:  # pragma: no cover
        log.warning("surface refinement skipped: %s", exc)
    mesh.metadata["voxel"] = voxel
    log.info("Mesh: %d vertices, %d faces in %.1fs", len(mesh.vertices), len(mesh.faces), time.time() - t0)
    return mesh


def refine_surface(mesh, voxel: float, unit: float) -> None:
    """Turn the raw marching-cubes surface into a clean architectural shell, in place.

    Marching cubes leaves three problems this fixes: flat walls/floors ripple with the voxel
    staircase; their corners are rounded instead of square; and furniture corners get smeared by
    plain smoothing. The steps:
      1. a short uniform smoothing pass so the surface normals settle (noisy normals confuse the
         plane detector).
      2. detect the room shell — floor, ceiling and the outermost wall on each side — then snap
         every vertex near a shell plane exactly onto it, repeating so the flattening pulls in the
         ripple a round at a time. Flat surfaces become mathematically flat and the wall/floor
         seams become hard 90° creases, because each side is pulled onto its own plane.
      3. feature-preserving smoothing of the *furniture* vertices only (weights fall off across a
         crease), so desk/monitor corners stay crisp instead of being rounded off.
      4. a tangential-only relaxation of the planar vertices, to even out their triangles without
         letting them drift off the plane.
    """
    V = np.asarray(mesh.vertices, np.float64)
    if len(V) < 50 or len(mesh.faces) < 20:
        return
    edges = np.asarray(mesh.edges_unique)
    ei = np.concatenate([edges[:, 0], edges[:, 1]])   # directed adjacency, both ways
    ej = np.concatenate([edges[:, 1], edges[:, 0]])
    nv = len(V)

    # 1. settle the normals
    V = _taubin(mesh, V, ei, ej, nv, iterations=3, lamb=0.5, mu=-0.53, weighted=False)
    mesh.vertices = V

    # 2. detect the shell once (on the settled surface), then snap onto it over a few rounds
    N = np.asarray(mesh.vertex_normals)
    shell = planes_mod.detect_shell(V, N, voxel, unit)
    assign = np.full(nv, -1, np.int32)
    for rnd in range(4):
        mesh.vertices = V
        N = np.asarray(mesh.vertex_normals)
        assign = planes_mod.classify(V, N, shell, voxel)
        # pull in any stray vertex ringed by one plane, so no bump is left sticking up as a spike
        assign = _close_assignment(assign, ei, ej, V, shell, voxel, nv)
        V = planes_mod.snap(V, assign, shell)
    mesh.vertices = V
    mesh.metadata["shell_planes"] = shell
    planar = assign >= 0

    # 3. feature-preserving smoothing of everything that is NOT on a shell plane
    if (~planar).any():
        V = _taubin(mesh, V, ei, ej, nv, iterations=6, lamb=0.55, mu=-0.58, weighted=True,
                    sharp_pow=4.0, frozen=planar)
        mesh.vertices = V

    # 4. tangential relaxation inside each plane, then a final hard snap so it is exactly flat
    if planar.any():
        V = _tangential_relax(V, ei, ej, nv, assign, shell, iterations=12, rate=0.5)
        V = planes_mod.snap(V, assign, shell)
        mesh.vertices = V
    log.info("Refined surface: %d shell planes, %d/%d vertices snapped flat", len(shell), int(planar.sum()), nv)


def _taubin(mesh, V, ei, ej, nv, iterations, lamb, mu, weighted=False, sharp_pow=4.0, frozen=None):
    """Taubin smoothing (shrink by lamb, inflate by mu). `weighted` makes it bilateral: a
    neighbour across a sharp edge barely pulls, so creases survive. `frozen` vertices never move."""
    move = None if frozen is None else ~frozen
    for _ in range(iterations):
        if weighted:
            mesh.vertices = V
            Nv = np.asarray(mesh.vertex_normals)
            w = np.clip(np.einsum("ij,ij->i", Nv[ei], Nv[ej]), 0.0, 1.0) ** sharp_pow + 1e-3
        else:
            w = np.ones(len(ei))
        for step in (lamb, mu):
            num = np.zeros((nv, 3))
            den = np.zeros(nv)
            np.add.at(num, ei, w[:, None] * V[ej])
            np.add.at(den, ei, w)
            ok = den > 0
            delta = np.zeros((nv, 3))
            delta[ok] = num[ok] / den[ok, None] - V[ok]
            if move is not None:
                delta[~move] = 0.0
            V = V + step * delta
    mesh.vertices = V
    return V


def _close_assignment(assign, ei, ej, V, shell, voxel, nv, iterations=3):
    """Morphological closing of the plane assignment over the mesh graph: an unassigned vertex that
    is mostly surrounded by one plane's vertices, and lies within reach of that plane, joins it.
    This swallows the lone bumps that would otherwise be left standing proud as spikes once their
    neighbours are flattened."""
    deg = np.bincount(ei, minlength=nv).astype(float)
    reach = 4.0 * voxel
    for _ in range(iterations):
        votes = np.full((nv, len(shell)), 0.0)
        for pi in range(len(shell)):
            votes[:, pi] = np.bincount(ei, weights=(assign[ej] == pi).astype(float), minlength=nv)
        best = votes.argmax(1)
        bestn = votes.max(1)
        free = assign < 0
        take = free & (deg > 0) & (bestn >= 0.6 * deg)
        if not take.any():
            break
        rows = np.flatnonzero(take)
        # only if the plane is actually within reach (don't drag a distant vertex onto it)
        ax = np.array([shell[p]["axis"] for p in best[rows]])
        val = np.array([shell[p]["value"] for p in best[rows]])
        dist = np.abs(V[rows, ax] - val)
        ok = dist < reach
        assign[rows[ok]] = best[rows[ok]]
    return assign


def _tangential_relax(V, ei, ej, nv, assign, shell, iterations, rate):
    """Laplacian smoothing of planar vertices using only their same-plane neighbours, with the
    off-plane component of each move removed so they never leave the plane."""
    axis = np.full(nv, -1, np.int32)
    for i, p in enumerate(shell):
        axis[assign == i] = p["axis"]
    same = (assign[ei] == assign[ej]) & (assign[ei] >= 0)
    si, sj = ei[same], ej[same]
    planar = assign >= 0
    for _ in range(iterations):
        num = np.zeros((nv, 3))
        den = np.zeros(nv)
        np.add.at(num, si, V[sj])
        np.add.at(den, si, 1.0)
        ok = planar & (den > 0)
        delta = np.zeros((nv, 3))
        delta[ok] = num[ok] / den[ok, None] - V[ok]
        rows = np.flatnonzero(ok)
        delta[rows, axis[rows]] = 0.0            # stay exactly on the plane
        V = V + rate * delta
    return V


def floor_fill(mesh):
    """Estimate floor the camera never saw (under and behind furniture, between views).

    Floors are flat, so inside the outline of the floor that *was* seen, every gap is
    covered with a flat patch coloured like the nearest real floor. It is returned as a
    separate mesh so the viewer can show exactly what was estimated.
    Returns (trimesh or None, filled area in model units squared).
    """
    import trimesh
    from scipy.ndimage import binary_closing, distance_transform_edt
    from skimage.morphology import convex_hull_image

    voxel = float(mesh.metadata.get("voxel", 0.03))
    v = np.asarray(mesh.vertices)
    c = np.asarray(mesh.visual.vertex_colors)[:, :3].astype(np.float32)
    on_floor = np.abs(v[:, 1]) < 1.5 * voxel
    if on_floor.sum() < 200:
        return None, 0.0
    cell = 2.0 * voxel
    lo = v[on_floor][:, [0, 2]].min(axis=0)
    hi = v[on_floor][:, [0, 2]].max(axis=0)
    cols, rows = (np.ceil((hi - lo) / cell).astype(int) + 1)
    if cols * rows > 4_000_000:
        return None, 0.0
    gx = ((v[on_floor, 0] - lo[0]) / cell).astype(int)
    gz = ((v[on_floor, 2] - lo[1]) / cell).astype(int)
    seen = np.zeros((rows, cols), bool)
    seen[gz, gx] = True
    acc = np.zeros((rows, cols, 3), np.float32)
    cnt = np.zeros((rows, cols), np.float32)
    np.add.at(acc, (gz, gx), c[on_floor])
    np.add.at(cnt, (gz, gx), 1)
    color = acc / np.maximum(cnt, 1)[..., None]
    seen_clean = binary_closing(seen, iterations=1) | seen
    outline = convex_hull_image(seen_clean)
    fill = outline & ~seen
    if not fill.any():
        return None, 0.0
    _, (ri, ci) = distance_transform_edt(~seen, return_indices=True)
    fcol = color[ri, ci]
    rr, cc = np.nonzero(fill)
    x0 = lo[0] + cc * cell
    z0 = lo[1] + rr * cell
    y = float(np.median(v[on_floor, 1])) - 0.15 * voxel  # a hair below the real floor: no flicker
    n = len(rr)
    verts = np.empty((n * 4, 3), np.float32)
    verts[0::4] = np.column_stack([x0, np.full(n, y), z0])
    verts[1::4] = np.column_stack([x0 + cell, np.full(n, y), z0])
    verts[2::4] = np.column_stack([x0 + cell, np.full(n, y), z0 + cell])
    verts[3::4] = np.column_stack([x0, np.full(n, y), z0 + cell])
    base = np.arange(n) * 4
    faces = np.concatenate([np.column_stack([base, base + 2, base + 1]), np.column_stack([base, base + 3, base + 2])])
    vcol = np.repeat(np.clip(fcol[rr, cc], 0, 255).astype(np.uint8), 4, axis=0)
    patch = trimesh.Trimesh(vertices=verts, faces=faces,
                            vertex_colors=np.column_stack([vcol, np.full(len(vcol), 255, np.uint8)]), process=False)
    return patch, float(n * cell * cell)


def _drop_specks(mesh, min_faces: int = 60):
    """Remove floating crumbs left by noisy depth."""
    try:
        import trimesh
        labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=len(mesh.faces))
        counts = np.bincount(labels)
        keep = counts[labels] >= min_faces
        if keep.all():
            return mesh
        mesh.update_faces(keep)
        mesh.remove_unreferenced_vertices()
    except Exception as exc:  # pragma: no cover
        log.warning("speck removal skipped: %s", exc)
    return mesh


def write_mesh_glb(path: Path, mesh, fill=None) -> None:
    """Room surface plus (optionally) the estimated floor as a separately named node."""
    import trimesh

    scene = trimesh.Scene()
    scene.add_geometry(mesh, node_name="room_surface", geom_name="room_surface")
    if fill is not None:
        scene.add_geometry(fill, node_name="estimated_floor", geom_name="estimated_floor")
    tmp = path.with_suffix(".tmp.glb")
    scene.export(str(tmp))
    tmp.replace(path)
