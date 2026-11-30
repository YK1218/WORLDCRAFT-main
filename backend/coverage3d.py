"""3D scan coverage and Next-Best-View guidance (README §5.3).

Every keyframe's depth is ray-cast into a voxel grid in the room frame:
  - voxels the camera saw *through* are free,
  - voxels where the depth ended are surface, counted once per view, with the viewing direction,
  - everything else is unknown.

From that:
  - frontier       = free space next to unknown space: places nobody has looked at yet
  - low confidence = surface seen in only one view, or only from (almost) one direction
  - coverage %     = well-observed surface / (surface + frontier), so it only reaches 100% when
                     walls, floor *and* ceiling have been seen properly, not after a single sweep.

Next-Best-View: from where you are standing, try 48 camera directions (12 headings x 4 tilts)
and pick the one that would see the most frontier + low-confidence voxels. If nothing useful is
in sight from here, recommend walking toward the biggest unscanned area instead.
Directions: azimuth 0° = the way you faced at the start (-z), 90° = to its right (+x).
"""
from __future__ import annotations

import base64

import numpy as np

# minimap cell codes
EMPTY, SEEN, WALL, MISSING, WEAK, CEILING = 0, 1, 2, 3, 4, 5


def _wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


class CoverageGrid:
    def __init__(self, unit: float = 1.0, voxel_m: float = 0.1, half_m: float = 7.0,
                 y_lo_m: float = -0.4, y_hi_m: float = 3.4):
        self.unit = unit
        self.voxel = voxel_m * unit
        self.lo = np.array([-half_m, y_lo_m, -half_m]) * unit
        hi = np.array([half_m, y_hi_m, half_m]) * unit
        self.dims = np.ceil((hi - self.lo) / self.voxel).astype(int)
        n = int(np.prod(self.dims))
        self.free = np.zeros(n, np.uint16)
        self.hits = np.zeros(n, np.uint16)
        self.dirs = np.zeros((n, 3), np.float32)
        self.trail: list[dict] = []

    def _index(self, P):
        q = np.floor((P - self.lo) / self.voxel).astype(np.int64)
        ok = np.all((q >= 0) & (q < self.dims), axis=1)
        flat = (q[:, 0] * self.dims[1] + q[:, 1]) * self.dims[2] + q[:, 2]
        return flat, ok

    def integrate(self, f, T: np.ndarray, rays: tuple[int, int] = (112, 84)):
        """Ray-cast one keyframe (map frame) into the grid (room frame)."""
        H, W = f.depth.shape
        ys = np.linspace(2, H - 3, rays[1]).round().astype(int)
        xs = np.linspace(2, W - 3, rays[0]).round().astype(int)
        YY, XX = np.meshgrid(ys, xs, indexing="ij")
        ys, xs = YY.ravel(), XX.ravel()
        d = f.depth[ys, xs]
        ok = (d > 0) & np.isfinite(d)
        if f.conf is not None:
            ok &= f.conf[ys, xs] >= f.conf_cut
        if f.sky is not None:
            ok &= ~f.sky[ys, xs]
        ys, xs, d = ys[ok], xs[ok], d[ok]
        if len(d) == 0:
            return
        pix = np.stack([xs, ys, np.ones_like(xs)], 0).astype(np.float64)
        cam = (np.linalg.inv(f.K) @ pix) * d[None]
        M = T @ f.c2w
        P = (M[:3, :3] @ cam + M[:3, 3:4]).T
        o = M[:3, 3]
        v = P - o
        L = np.linalg.norm(v, axis=1)
        keep = L < 8.0 * self.unit
        P, v, L = P[keep], v[keep], L[keep]
        if len(L) == 0:
            return
        u = v / L[:, None]

        # free space along every 4th ray (dense enough to carve, cheap), stopping one voxel short
        step = 0.5 * self.voxel
        fr = slice(None, None, 4)
        Lf, uf = L[fr], u[fr]
        ts = np.arange(0, Lf.max(), step, dtype=np.float32)
        mask = ts[None, :] < (Lf[:, None] - self.voxel)
        S = o[None, None, :].astype(np.float32) + uf[:, None, :].astype(np.float32) * ts[None, :, None]
        idx, inb = self._index(S[mask])
        fidx = np.unique(idx[inb])
        self.free[fidx] = np.minimum(self.free[fidx].astype(np.int32) + 1, 65000).astype(np.uint16)

        # surface: once per voxel per view, remembering where it was seen from
        hidx, hin = self._index(P)
        hidx, hu = hidx[hin], -u[hin]
        uniq, inv = np.unique(hidx, return_inverse=True)
        acc = np.zeros((len(uniq), 3))
        np.add.at(acc, inv, hu)
        acc /= np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-9)
        self.hits[uniq] = np.minimum(self.hits[uniq].astype(np.int32) + 1, 65000).astype(np.uint16)
        self.dirs[uniq] += acc.astype(np.float32)

        fwd = M[:3, 2]
        self.trail.append({"kf": f.idx, "x": round(float(o[0]), 3), "y": round(float(o[1]), 3),
                           "z": round(float(o[2]), 3),
                           "yaw": round(float(np.degrees(np.arctan2(fwd[0], -fwd[2]))) % 360.0, 1),
                           "pitch": round(float(np.degrees(np.arcsin(np.clip(fwd[1], -1, 1)))), 1)})

    # ------------------------------------------------------------------ analysis
    def summarize(self, recent_quality: dict | None = None, done_floor: float = 0.85,
                  single_spot: bool = False) -> dict:
        """single_spot: quick scan from one place. Every surface is seen from one direction there,
        so "one angle only" is not flagged, and the phone does the guiding (no Next-Best-View)."""
        dims = self.dims
        hits = self.hits.reshape(dims)
        free = self.free.reshape(dims)
        surface = (hits > 0) & (hits.astype(np.float32) >= 0.25 * free.astype(np.float32))
        freesp = (free > 0) & ~surface
        unknown = (free == 0) & (hits == 0)

        if surface.sum() < 30 or not self.trail:
            return {"percent": 0, "guidance": {"action": "scan", "done": False,
                                               "text": "Move slowly so the first map can be built."}}

        # Room box from observed surfaces (robust), floor at y = 0.
        sx, sy, sz = np.nonzero(surface)
        cx = self.lo[0] + (sx + 0.5) * self.voxel
        cy = self.lo[1] + (sy + 0.5) * self.voxel
        cz = self.lo[2] + (sz + 0.5) * self.voxel
        x0, x1 = np.percentile(cx, [2, 98])
        z0, z1 = np.percentile(cz, [2, 98])
        top = max(float(np.percentile(cy, 99)), max(t["y"] for t in self.trail) + 0.3 * self.unit)
        ix0, ix1 = self._ax(x0, 0), self._ax(x1, 0)
        iz0, iz1 = self._ax(z0, 2), self._ax(z1, 2)
        iy0, iy1 = self._ax(0.05 * self.unit, 1), self._ax(top, 1)
        box = np.zeros(dims, bool)
        box[ix0:ix1 + 1, iy0:iy1 + 1, iz0:iz1 + 1] = True

        unk_nb = np.zeros(dims, bool)
        for ax in range(3):
            for sh in (1, -1):
                unk_nb |= np.roll(unknown, sh, axis=ax)
        frontier = freesp & unk_nb & box

        dirs = self.dirs.reshape(*dims, 3)
        n = np.maximum(hits, 1).astype(np.float32)
        resultant = np.linalg.norm(dirs, axis=-1) / n
        if single_spot:
            weak = np.zeros(dims, bool)
        else:
            weak = surface & box & ((hits < 2) | (resultant > 0.995))
        good = surface & box & ~weak

        n_good, n_weak, n_front = int(good.sum()), int(weak.sum()), int(frontier.sum())
        percent = int(round(100 * n_good / max(1, n_good + n_weak + n_front)))

        fpos = self._centers(frontier)
        wpos = self._centers(weak)
        if single_spot:
            guidance = {"action": "sweep", "done": False, "percent": percent,
                        "text": "Hidden from this spot (behind furniture) shows orange on the map."}
        else:
            guidance = self._next_best_view(fpos, wpos, top, recent_quality, percent, n_front, n_weak, n_good)

        return {
            "percent": percent,
            "surface_good": n_good, "surface_weak": n_weak, "frontier": n_front,
            "minimap": self._minimap(surface, weak, freesp, frontier, ix0, ix1, iz0, iz1, top),
            "voxels": {"size": round(float(self.voxel), 4),
                       "frontier": _sample(fpos, 2500), "weak": _sample(wpos, 2500)},
            "trail": self.trail[-400:],
            "current": self.trail[-1],
            "room_top": round(top, 3),
            "guidance": guidance,
        }

    def _ax(self, v, axis):
        return int(np.clip((v - self.lo[axis]) / self.voxel, 0, self.dims[axis] - 1))

    def _centers(self, mask):
        i = np.argwhere(mask)
        return self.lo + (i + 0.5) * self.voxel

    def _minimap(self, surface, weak, freesp, frontier, ix0, ix1, iz0, iz1, top):
        """Top view, fixed orientation: rows go from -z (start direction, top) to +z."""
        pad = 3
        ax0, ax1 = max(0, ix0 - pad), min(self.dims[0] - 1, ix1 + pad)
        az0, az1 = max(0, iz0 - pad), min(self.dims[2] - 1, iz1 + pad)
        iy_floor = self._ax(0.15 * self.unit, 1)
        iy_body = self._ax(2.0 * self.unit, 1)
        # Gaps in the top 40 cm of the room count as "ceiling", everything below as floor/wall gaps.
        iy_split = min(iy_body, self._ax(top - 0.4 * self.unit, 1))
        sl = (slice(ax0, ax1 + 1), slice(None), slice(az0, az1 + 1))
        surf, wk, fr, fs = surface[sl], weak[sl], frontier[sl], freesp[sl]
        wall = surf[:, iy_floor:iy_body + 1, :].any(axis=1)
        wall_weak = wall & ~(surf[:, iy_floor:iy_body + 1, :] & ~wk[:, iy_floor:iy_body + 1, :]).any(axis=1)
        floor_seen = surf[:, :iy_floor, :].any(axis=1) | fs[:, :iy_floor + 3, :].any(axis=1)
        missing_low = fr[:, :iy_split, :].any(axis=1)        # gaps at floor / wall height
        ceiling_gap = fr[:, iy_split:, :].any(axis=1)        # only the ceiling above is missing
        grid = np.zeros(wall.shape, np.uint8)  # (x, z)
        inside = np.zeros(wall.shape, bool)
        inside[ix0 - ax0:ix1 - ax0 + 1, iz0 - az0:iz1 - az0 + 1] = True
        grid[inside & ~floor_seen & ~wall] = MISSING
        grid[floor_seen] = SEEN
        grid[ceiling_gap & inside & floor_seen & ~wall] = CEILING
        grid[missing_low & inside & ~wall] = MISSING
        grid[wall] = WALL
        grid[wall_weak] = WEAK
        g = grid.T.copy()  # rows = z, cols = x
        return {"cols": int(g.shape[1]), "rows": int(g.shape[0]), "cell": round(float(self.voxel), 4),
                "origin": [round(float(self.lo[0] + ax0 * self.voxel), 4), round(float(self.lo[2] + az0 * self.voxel), 4)],
                "data": base64.b64encode(g.tobytes()).decode("ascii")}

    def _next_best_view(self, fpos, wpos, top, quality, percent, n_front, n_weak, n_good):
        cur = self.trail[-1]
        c = np.array([cur["x"], cur["y"], cur["z"]])
        if quality and quality.get("lost"):
            return {"action": "relocate", "done": False, "turn_deg": None, "target": None,
                    "text": "Tracking lost. Point the camera back at something you already scanned, then move slower."}
        if quality and quality.get("blurry_rate", 0) > 0.4:
            slow = "Too fast: frames are blurry. Move slower. "
        else:
            slow = ""

        targets = np.concatenate([fpos, wpos]) if len(wpos) else fpos
        weights = np.concatenate([np.ones(len(fpos)), np.full(len(wpos), 0.5)])
        kinds = np.concatenate([np.zeros(len(fpos), int), np.ones(len(wpos), int)])
        if len(targets) > 30000:
            sel = np.random.default_rng(0).choice(len(targets), 30000, replace=False)
            targets, weights, kinds = targets[sel], weights[sel], kinds[sel]

        total = float(weights.sum())
        if percent >= 92 or total < 25 or (n_front < 40 and n_weak <= 0.15 * (n_good + n_weak)):
            return {"action": "done", "done": True, "turn_deg": None, "target": None, "percent": percent,
                    "text": "Room looks complete. Press Build 3D model."}

        v = targets - c
        dist = np.linalg.norm(v, axis=1)
        u = v / np.maximum(dist, 1e-9)[:, None]
        yaws = np.arange(0, 360, 30.0)
        pitches = np.array([-40.0, -15.0, 10.0, 35.0])
        Y, Pt = np.meshgrid(np.radians(yaws), np.radians(pitches), indexing="ij")
        D = np.stack([np.cos(Pt) * np.sin(Y), np.sin(Pt), -np.cos(Pt) * np.cos(Y)], -1).reshape(-1, 3)
        cosang = u @ D.T                                  # (targets, 48)
        reach = (dist > 0.3 * self.unit) & (dist < 5.0 * self.unit)
        vis = (cosang > np.cos(np.radians(28))) & reach[:, None]
        w = (weights / (1 + 0.25 * dist / self.unit))[:, None]
        score = (vis * w).sum(axis=0)
        best = int(np.argmax(score))
        by, bp = yaws[best // len(pitches)], pitches[best % len(pitches)]

        if score[best] < 6 and total > 60:
            # Nothing useful in view from here: walk toward the biggest unscanned area.
            far = fpos if len(fpos) else targets
            centre = _largest_cluster_xz(far, self.voxel * 3)
            dx, dz = centre[0] - c[0], centre[1] - c[2]
            bearing = float(np.degrees(np.arctan2(dx, -dz)))
            turn = round(float(_wrap180(bearing - cur["yaw"])), 1)
            meters = float(np.hypot(dx, dz)) / self.unit
            where = f"about {meters:.1f} m" if self.unit == 1.0 else "across the room"
            return {"action": "move", "done": False, "turn_deg": turn, "target_yaw": round(bearing % 360, 1),
                    "target_pitch": 0.0, "target": [round(float(centre[0]), 3), 0.0, round(float(centre[1]), 3)],
                    "percent": percent,
                    "text": slow + f"Walk toward the orange area on the map ({where}) and look around there."}

        inview = vis[:, best]
        tk = kinds[inview]
        ty = targets[inview][:, 1]
        if len(ty) and np.mean(ty < 0.3 * self.unit) > 0.5:
            reason = "floor not scanned"
        elif len(ty) and np.mean(ty > top - 0.4 * self.unit) > 0.5:
            reason = "ceiling not scanned"
        elif len(tk) and np.mean(tk == 1) > 0.6:
            reason = "only seen from one angle so far"
        else:
            reason = "not scanned yet"
        turn = round(float(_wrap180(by - cur["yaw"])), 1)
        tilt = "tilt down" if bp <= -30 else "tilt slightly down" if bp < -5 and cur["pitch"] > -5 else \
               "tilt up" if bp >= 30 else ""
        tgt = c + D[best] * 2.0 * self.unit
        if abs(turn) < 20:
            head = (tilt[0].upper() + tilt[1:]) if tilt else "Hold this direction"
        elif abs(turn) > 150:
            head = "Turn around" + (f" and {tilt}" if tilt else "")
        else:
            head = f"Turn {'right' if turn > 0 else 'left'} {int(round(abs(turn) / 5) * 5)}°" + (f" and {tilt}" if tilt else "")
        return {"action": "look", "done": False, "turn_deg": turn, "target_yaw": float(by), "target_pitch": float(bp),
                "target": [round(float(x), 3) for x in tgt], "reason": reason, "percent": percent,
                "text": slow + f"{head}: {reason}."}


def _sample(P, k):
    if len(P) > k:
        P = P[np.random.default_rng(1).choice(len(P), k, replace=False)]
    return np.round(P, 2).tolist()


def _largest_cluster_xz(P, cell):
    """Centre (x, z) of the densest patch of points on the floor plan."""
    q = np.floor(P[:, [0, 2]] / cell).astype(np.int64)
    keys, counts = np.unique(q, axis=0, return_counts=True)
    # 3x3 neighbourhood density
    lookup = {tuple(k): c for k, c in zip(keys, counts)}
    best, best_k = -1, keys[0]
    for k in keys:
        s = sum(lookup.get((k[0] + a, k[1] + b), 0) for a in (-1, 0, 1) for b in (-1, 0, 1))
        if s > best:
            best, best_k = s, k
    return (best_k + 0.5) * cell
