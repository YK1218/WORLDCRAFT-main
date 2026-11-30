// Rearrange a scanned room: every object found by SAM + geometry is its own model.
// Press on an object and drag: a translucent copy follows the pointer and lands on whatever is
// under it (the floor, or the top of a table, shelf, stool…). It turns teal where it may go and
// red (with the reason) where it may not. Let go on teal to move the object there.
// Things standing on it move with it. R / Shift+R (or the buttons) turn it by 15°.
//
// The same placement rules run on the server (backend/scene_edit.py) before a move is saved.

import { THREE, loadMesh, loadPoints, disposeTree, shapeObject, OBJECT_PALETTE } from './scene3d.js';

const OK = new THREE.Color(0.55, 1.0, 0.92);
const BAD = new THREE.Color(1.0, 0.42, 0.38);
const STEP = 15;
const num = (id) => (id.startsWith('obj_') ? parseInt(id.split('_')[1], 10) : id);

// ------------------------------------------------------------------ placement rules

function wallDist(x, z, w) {
  const p = [x, 0, z];
  const f = w.fit;
  return f.sign * p[f.axis_index] - (f.a + f.b * p[2 - f.axis_index]);
}

function inPoly(x, z, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [x1, z1] = poly[i];
    const [x2, z2] = poly[j];
    if ((z1 > z) !== (z2 > z) && x < ((x2 - x1) * (z - z1)) / (z2 - z1 + 1e-12) + x1) inside = !inside;
  }
  return inside;
}

function area(poly) {
  let a = 0;
  for (let i = 0; i < poly.length; i++) {
    const [x1, z1] = poly[i];
    const [x2, z2] = poly[(i + 1) % poly.length];
    a += x1 * z2 - x2 * z1;
  }
  return Math.abs(a) / 2;
}

function overlap(A, B, tol) {
  for (const poly of [A, B]) {
    for (let i = 0; i < poly.length; i++) {
      const e = [poly[(i + 1) % poly.length][0] - poly[i][0], poly[(i + 1) % poly.length][1] - poly[i][1]];
      let n = [-e[1], e[0]];
      const ln = Math.hypot(n[0], n[1]);
      if (ln < 1e-9) continue;
      n = [n[0] / ln, n[1] / ln];
      const pa = A.map((p) => p[0] * n[0] + p[1] * n[1]);
      const pb = B.map((p) => p[0] * n[0] + p[1] * n[1]);
      if (Math.max(...pa) <= Math.min(...pb) + tol || Math.max(...pb) <= Math.min(...pa) + tol) return false;
    }
  }
  return true;
}

/** The object's box with its anchor at `anchor`, turned by rot degrees from how it was scanned. */
export function posed(o, anchor, rot) {
  const orig = o.original || o;
  const a0 = o.anchor;
  const r = (rot * Math.PI) / 180;
  const c = Math.cos(r), s = Math.sin(r);
  const tf = (x, z) => {
    const dx = x - a0[0], dz = z - a0[2];
    return [anchor[0] + dx * c + dz * s, anchor[2] - dx * s + dz * c];
  };
  const dy = anchor[1] - a0[1];
  const [cx, cz] = tf(orig.center[0], orig.center[2]);
  return {
    id: o.id, footprint: orig.footprint.map(([x, z]) => tf(x, z)), center: [cx, orig.center[1] + dy, cz],
    bottom: orig.bottom + dy, top: orig.top + dy, size: o.size,
  };
}

export function checkMoves(scene, moves, u = 1) {
  const objs = new Map(scene.objects.map((o) => [o.id, o]));
  const fresh = new Map(moves.map((m) => [m.id, posed(objs.get(m.id), m.anchor, m.rotation_deg)]));
  const current = scene.objects.map((o) => fresh.get(o.id) || o);
  const walls = ((scene.structure || {}).walls || []).filter((w) => w.fit);
  const bounds = scene.room && scene.room.bounds;
  const reasons = {};
  for (const m of moves) {
    const b = fresh.get(m.id);
    const why = checkOne(b, current, walls, bounds, u);
    if (why) reasons[m.id] = why;
  }
  return reasons;
}

function checkOne(b, current, walls, bounds, u) {
  for (const w of walls) {
    if (b.footprint.some(([x, z]) => wallDist(x, z, w) > 0.02 * u)) return 'Goes through the wall';
  }
  if (!walls.length && bounds) {
    const out = b.footprint.some(([x, z]) => x < bounds.min[0] || x > bounds.max[0] || z < bounds.min[2] || z > bounds.max[2]);
    if (out) return 'Outside the room';
  }
  if (b.bottom > 0.03 * u) {
    const sup = current.find((s) => s.id !== b.id && Math.abs(s.top - b.bottom) < 0.04 * u && inPoly(b.center[0], b.center[2], s.footprint));
    if (!sup) return 'Nothing to stand on here';
    if (area(b.footprint) > 1.3 * area(sup.footprint)) return `Too big to stand on #${num(sup.id)}`;
    if (b.footprint.filter(([x, z]) => inPoly(x, z, sup.footprint)).length < 2) return `Would hang off #${num(sup.id)}`;
  }
  for (const s of current) {
    if (s.id === b.id) continue;
    if (Math.min(b.top, s.top) - Math.max(b.bottom, s.bottom) <= 0.04 * u) continue;
    if (overlap(b.footprint, s.footprint, 0.01 * u)) return `Bumps into #${num(s.id)}`;
  }
  return null;
}

// ------------------------------------------------------------------ the arranger

export function createArranger({ stage, scanId, scene, unit = 1, onChange, onSelect, toast, look = 'shapes' }) {
  const root = new THREE.Group();
  root.name = 'objects';
  const items = new Map();        // id -> { o, group, model, frame, pick }
  const raycaster = new THREE.Raycaster();
  raycaster.params.Points.threshold = 0.02 * unit;
  const host = stage.renderer.domElement.parentElement;
  const canvas = stage.renderer.domElement;
  const tip = document.createElement('div');
  tip.className = 'drag-tip';
  tip.hidden = true;
  host.appendChild(tip);
  let selected = null;
  let drag = null;
  let pending = null;
  let showBoxes = true;
  let tinted = false;
  const base = `/scans/${encodeURIComponent(scanId)}/`;

  // --- build one movable group per object
  async function addItem(o) {
    const group = new THREE.Group();
    group.userData.id = o.id;
    const local = new THREE.Group();   // the object as scanned, relative to its anchor
    group.add(local);
    // two looks: simple shapes (boxes / cylinders) or the scanned model, loaded when first needed
    const shape = o.primitives && o.primitives.length ? shapeObject(o) : null;
    if (shape) local.add(shape);
    const model = shape && look === 'shapes' ? null : await loadScan(o, local);
    const orig = o.original || o;
    const [sx, sy, sz] = o.size;
    const box = new THREE.Group();
    box.position.set(orig.center[0] - o.anchor[0], orig.center[1] - o.anchor[1], orig.center[2] - o.anchor[2]);
    box.rotation.y = THREE.MathUtils.degToRad(orig.yaw_deg || 0);
    const frame = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(sx, sy, sz)),
      new THREE.LineBasicMaterial({ color: 0xf4f1e8, transparent: true, opacity: 0.9 }));
    const pick = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz),
      new THREE.MeshBasicMaterial({ color: 0xf4f1e8, transparent: true, opacity: 0.0, depthWrite: false }));
    pick.userData.id = o.id;
    box.add(frame, pick);
    const label = numberSprite(String(num(o.id)), unit);
    label.position.set(0, sy / 2 + 0.13 * unit, 0);
    box.add(label);
    local.add(box);
    place(group, o.placement);
    root.add(group);
    const it = { o, group, model, shape, local, frame, pick, label, painted: null };
    items.set(o.id, it);
    paint(it);
    return it;
  }

  async function build() {
    await Promise.all(scene.objects.map((o) => addItem(o)));
    setBoxes(showBoxes);
    applyLook();
  }

  // --- colours: repaint an object, keeping its own light and shade (backend/appearance.py does the same)
  const luma = (r, g, b) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
  function paintModel(model, hex) {
    model?.traverse((c) => {
      const attr = c.geometry?.getAttribute?.('color');
      if (!attr) return;
      const ud = c.geometry.userData;
      if (!ud.origColor) {
        ud.origColor = attr.array.slice();
        const n = attr.count, step = Math.max(1, Math.floor(n / 4000)), Ls = [];
        for (let i = 0; i < n; i += step) Ls.push(luma(ud.origColor[i * 3], ud.origColor[i * 3 + 1], ud.origColor[i * 3 + 2]));
        Ls.sort((a, b) => a - b);
        ud.refL = Math.max(Ls[Math.floor(Ls.length / 2)] || 0.2, 0.01);
      }
      const src = ud.origColor, dst = attr.array;
      if (!hex) { dst.set(src); attr.needsUpdate = true; return; }
      const t = new THREE.Color(hex);
      for (let i = 0; i < attr.count; i++) {
        const k = Math.min(1.6, Math.max(0.25, luma(src[i * 3], src[i * 3 + 1], src[i * 3 + 2]) / ud.refL));
        dst[i * 3] = Math.min(1, t.r * k); dst[i * 3 + 1] = Math.min(1, t.g * k); dst[i * 3 + 2] = Math.min(1, t.b * k);
      }
      attr.needsUpdate = true;
    });
  }
  function partHex(partHex0, baseHex, hex) {
    const p = new THREE.Color(partHex0), b = new THREE.Color(baseHex || partHex0), t = new THREE.Color(hex);
    const k = Math.min(1.5, Math.max(0.35, luma(p.r, p.g, p.b) / Math.max(luma(b.r, b.g, b.b), 0.01)));
    return new THREE.Color(Math.min(1, t.r * k), Math.min(1, t.g * k), Math.min(1, t.b * k)).getHexString();
  }
  function paint(it, hexOverride) {
    const hex = hexOverride !== undefined ? hexOverride : (it.o.appearance && it.o.appearance.color) || null;
    it.shape?.traverse((c) => {
      if (!c.isMesh || !c.material?.color) return;
      c.userData.orig ||= c.userData.base;
      c.userData.base = hex ? `#${partHex(c.userData.orig, it.o.color, hex)}` : c.userData.orig;
      if (!tinted) c.material.color.set(c.userData.base);
    });
    paintModel(it.model, hex);
    it.painted = hex;
  }

  async function loadScan(o, local) {
    let model = null;
    try {
      const v = o.model_version ? `?v=${o.model_version}` : '';
      model = o.model_kind === 'mesh' ? await loadMesh(base + o.model + v) : await loadPoints(base + (o.points_file || o.model) + v, 0.012 * unit);
    } catch {
      try { model = await loadPoints(base + o.points_file, 0.012 * unit); } catch { model = null; }
    }
    if (model) local.add(model);
    return model;
  }

  function applyLook() {
    for (const it of items.values()) {
      if (it.shape) it.shape.visible = look === 'shapes' || !it.model;
      if (it.model) it.model.visible = look === 'scan' || !it.shape;
    }
  }

  // Colour by object: every object in its own clear colour (shapes fully, scans tinted)
  function setTint(on) {
    tinted = on;
    let n = 0;
    for (const it of items.values()) {
      const hex = OBJECT_PALETTE[n++ % OBJECT_PALETTE.length];
      const col = new THREE.Color(hex);
      const soft = col.clone().lerp(new THREE.Color(1, 1, 1), 0.35);
      it.shape?.traverse((c) => {
        if (c.isMesh && c.material?.color) c.material.color.set(on ? col : new THREE.Color(c.userData.base));
      });
      it.model?.traverse((c) => {
        if ((c.isMesh || c.isPoints) && c.material?.color) c.material.color.copy(on ? soft : new THREE.Color(1, 1, 1));
      });
    }
  }

  async function setLook(l) {
    look = l;
    if (l === 'scan') {
      await Promise.all([...items.values()].filter((it) => !it.model).map(async (it) => {
        it.model = await loadScan(it.o, it.local);
        if (it.painted) paintModel(it.model, it.painted);
      }));
    }
    applyLook();
    if (tinted) setTint(true);
  }

  function place(group, p) {
    group.position.set(p.anchor[0], p.anchor[1], p.anchor[2]);
    group.rotation.y = THREE.MathUtils.degToRad(p.rotation_deg || 0);
  }

  function setBoxes(on) {
    showBoxes = on;
    for (const it of items.values()) {
      it.frame.visible = on || it.o.id === selected;
      it.label.visible = on || it.o.id === selected;
    }
  }

  function select(id) {
    selected = id;
    for (const it of items.values()) {
      const me = it.o.id === id;
      it.frame.material.color.set(me ? 0xff8a3d : 0xf4f1e8);
      it.frame.material.opacity = id && !me ? 0.35 : 0.9;
    }
    setBoxes(showBoxes);
    onSelect?.(id);
  }

  // --- what stands on what (moves together)
  function riders(id) {
    const out = [];
    const walk = (pid) => {
      for (const r of scene.relationships || []) {
        if (r.predicate === 'on' && r.object === pid && !out.includes(r.subject) && r.subject !== id) {
          out.push(r.subject);
          walk(r.subject);
        }
      }
    };
    walk(id);
    return out;
  }

  // --- pointer helpers
  const ndc = new THREE.Vector2();
  function rayAt(e) {
    const r = canvas.getBoundingClientRect();
    ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    raycaster.setFromCamera(ndc, stage.camera);
    return raycaster.ray;
  }

  function pickAt(e) {
    rayAt(e);
    if (!root.visible) return null;
    const picks = [...items.values()].map((it) => it.pick);
    const hit = raycaster.intersectObjects(picks, false)[0];
    return hit ? hit.object.userData.id : null;
  }

  /** Where the dragged object would land: the nearest surface under the pointer. */
  function landing(e, exclude) {
    const ray = rayAt(e);
    let best = null;
    const tryPlane = (y, sup, poly) => {
      if (Math.abs(ray.direction.y) < 1e-6) return;
      const t = (y - ray.origin.y) / ray.direction.y;
      if (t <= 0) return;
      const x = ray.origin.x + t * ray.direction.x;
      const z = ray.origin.z + t * ray.direction.z;
      if (poly && !inPoly(x, z, poly)) return;
      if (!best || t < best.t) best = { t, x, y, z, sup };
    };
    tryPlane(0, 'floor', null);
    for (const o of scene.objects) {
      if (exclude.has(o.id)) continue;
      tryPlane(o.top, o.id, o.footprint);
    }
    return best;
  }

  // --- ghost (translucent copy that follows the pointer)
  function makeGhost(it) {
    const g = it.group.clone(true);
    g.traverse((c) => {
      if (!c.material) return;
      const one = (m) => {
        const k = m.clone();
        k.transparent = true;
        k.depthWrite = false;
        if (c.isSprite) k.opacity = 0.9;
        else if (c.isLineSegments) k.opacity = 1;
        else if (c.isMesh && c.userData.id) k.opacity = 0.14;   // box fill: shows the footprint
        else k.opacity = 0.5;                                    // the object itself, see-through
        return k;
      };
      c.material = Array.isArray(c.material) ? c.material.map(one) : one(c.material);
      c.renderOrder = 5;
    });
    return g;
  }

  function tint(g, color) {
    g.traverse((c) => {
      if (!c.material || c.isSprite) return;
      (Array.isArray(c.material) ? c.material : [c.material]).forEach((m) => m.color && m.color.copy(color));
    });
  }

  let pending0 = null;   // where the press started
  function startDrag(id, e) {
    const it = items.get(id);
    const ids = [id, ...riders(id)];
    const p0 = it.o.placement;
    drag = {
      id, ids, rot: 0, valid: false, moves: null,
      parts: ids.map((oid) => {
        const x = items.get(oid);
        const ghost = makeGhost(x);
        stage.scene.add(ghost);
        const p = x.o.placement;
        return { id: oid, ghost, rel: [p.anchor[0] - p0.anchor[0], p.anchor[1] - p0.anchor[1], p.anchor[2] - p0.anchor[2]],
                 rot0: p.rotation_deg || 0 };
      }),
    };
    // keep the spot you grabbed under the pointer (no jump to the object's middle)
    const ray = rayAt(pending0 || e);
    const yTop = it.o.top;
    if (Math.abs(ray.direction.y) > 1e-6) {
      const t = (yTop - ray.origin.y) / ray.direction.y;
      if (t > 0) drag.off = [p0.anchor[0] - (ray.origin.x + t * ray.direction.x), p0.anchor[2] - (ray.origin.z + t * ray.direction.z)];
    }
    drag.off ||= [0, 0];
    stage.controls.enabled = false;
    select(id);
    updateDrag(e);
  }

  function updateDrag(e) {
    if (!drag) return;
    if (e) drag.lastEvent = e;
    const ev = drag.lastEvent;
    const hit = landing(ev, new Set(drag.ids));
    if (!hit) return;
    hit.x += drag.off[0];
    hit.z += drag.off[1];
    const r = (drag.rot * Math.PI) / 180;
    const c = Math.cos(r), s = Math.sin(r);
    drag.moves = drag.parts.map((p) => {
      const [dx, dy, dz] = p.rel;
      const anchor = [hit.x + dx * c + dz * s, hit.y + dy, hit.z - dx * s + dz * c];
      const rotation_deg = p.rot0 + drag.rot;
      place(p.ghost, { anchor, rotation_deg });
      return { id: p.id, anchor: anchor.map((v) => Math.round(v * 1000) / 1000), rotation_deg };
    });
    const reasons = checkMoves(scene, drag.moves, unit);
    const why = Object.entries(reasons)[0];
    drag.valid = !why;
    drag.parts.forEach((p) => tint(p.ghost, drag.valid ? OK : BAD));
    const where = hit.sup === 'floor' ? 'on the floor' : `on #${num(hit.sup)}`;
    tip.textContent = drag.valid ? `Place ${where}` : (why[0] === drag.id ? why[1] : `#${num(why[0])}: ${why[1]}`);
    tip.dataset.ok = String(drag.valid);
    const rect = host.getBoundingClientRect();
    tip.hidden = false;
    const x = Math.max(4, Math.min(ev.clientX - rect.left + 14, rect.width - tip.offsetWidth - 4));
    const y = Math.max(4, Math.min(ev.clientY - rect.top + 14, rect.height - tip.offsetHeight - 4));
    tip.style.transform = `translate(${x}px, ${y}px)`;
  }

  function endDrag(commit) {
    if (!drag) return;
    const d = drag;
    drag = null;
    d.parts.forEach((p) => { stage.scene.remove(p.ghost); disposeGhost(p.ghost); });
    tip.hidden = true;
    stage.controls.enabled = true;
    if (!commit) return;
    if (!d.valid || !d.moves) {
      toast?.(`Can't place it there: ${tip.textContent}`, 'bad');
      return;
    }
    save(d.moves);
  }

  function disposeGhost(g) {
    g.traverse((c) => { if (c.material) (Array.isArray(c.material) ? c.material : [c.material]).forEach((m) => m.dispose()); });
  }

  async function save(moves) {
    try {
      const res = await fetch(`/api/scans/${encodeURIComponent(scanId)}/moves`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ moves }),
      });
      const out = await res.json();
      if (!res.ok) throw new Error(out.detail || res.status);
      if (!out.ok) {
        const [id, why] = Object.entries(out.reasons)[0];
        toast?.(`Not saved: #${num(id)} ${why}`, 'bad');
        return;
      }
      applyServer(out);
      toast?.(`Moved #${moves.map((m) => num(m.id)).join(', #')}`, 'ok');
    } catch (err) {
      toast?.(`Could not save the move: ${err.message}`, 'bad');
    }
  }

  async function applyServer(out) {
    if (!out.objects) return;
    scene.objects = out.objects;
    scene.relationships = out.relationships;
    if (out.revision) scene.revision = out.revision;
    if (out.edits !== undefined) scene.edits = new Array(out.edits).fill(null);
    const ids = new Set(scene.objects.map((o) => o.id));
    for (const [id, it] of [...items]) {
      if (ids.has(id)) continue;
      root.remove(it.group);
      disposeTree(it.group);
      items.delete(id);
      if (selected === id) select(null);
    }
    const fresh = [];
    for (const o of scene.objects) {
      const it = items.get(o.id);
      if (!it) { fresh.push(addItem(o)); continue; }
      const before = it.painted;
      it.o = o;
      animateTo(it.group, o.placement);
      if (before !== ((o.appearance && o.appearance.color) || null)) paint(it);
    }
    if (fresh.length) {
      await Promise.all(fresh);
      setBoxes(showBoxes);
      applyLook();
      if (tinted) setTint(true);
    }
    onChange?.(scene, out);
  }

  function animateTo(group, p) {
    const from = group.position.clone();
    const fromR = group.rotation.y;
    const to = new THREE.Vector3(...p.anchor);
    let toR = THREE.MathUtils.degToRad(p.rotation_deg || 0);
    while (toR - fromR > Math.PI) toR -= 2 * Math.PI;
    while (toR - fromR < -Math.PI) toR += 2 * Math.PI;
    const t0 = performance.now();
    const step = (t) => {
      const k = Math.min(1, (t - t0) / 220);
      const e = 1 - (1 - k) ** 3;
      group.position.lerpVectors(from, to, e);
      group.rotation.y = fromR + (toR - fromR) * e;
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  // --- turning without dragging (selected object, in place)
  function rotateSelected(deg) {
    if (drag) { drag.rot += deg; updateDrag(); return; }
    if (!selected) return;
    const it = items.get(selected);
    const ids = [selected, ...riders(selected)];
    const p0 = it.o.placement;
    const r = (deg * Math.PI) / 180;
    const c = Math.cos(r), s = Math.sin(r);
    const moves = ids.map((oid) => {
      const p = items.get(oid).o.placement;
      const dx = p.anchor[0] - p0.anchor[0], dz = p.anchor[2] - p0.anchor[2];
      return { id: oid, anchor: [p0.anchor[0] + dx * c + dz * s, p.anchor[1], p0.anchor[2] - dx * s + dz * c],
               rotation_deg: (p.rotation_deg || 0) + deg };
    });
    const reasons = checkMoves(scene, moves, unit);
    const why = Object.values(reasons)[0];
    if (why) { toast?.(`Can't turn it here: ${why}`, 'bad'); return; }
    save(moves);
  }

  // --- events (capture phase on the stage, so orbiting doesn't start when you press an object)
  function onDown(e) {
    if (e.button !== undefined && e.button !== 0) return;
    const id = pickAt(e);
    if (!id) return;
    e.stopPropagation();
    e.preventDefault();
    stage.controls.enabled = false;
    pending = { id, x: e.clientX, y: e.clientY, pointerId: e.pointerId };
    try { canvas.setPointerCapture(e.pointerId); } catch { /* ignore */ }
  }
  function onMove(e) {
    if (drag) { updateDrag(e); return; }
    if (pending && Math.hypot(e.clientX - pending.x, e.clientY - pending.y) > 6) {
      const id = pending.id;
      pending0 = { clientX: pending.x, clientY: pending.y };
      pending = null;
      startDrag(id, e);
      pending0 = null;
    }
  }
  function onUp(e) {
    if (drag) { endDrag(true); return; }
    if (pending) {
      select(selected === pending.id ? null : pending.id);
      pending = null;
      stage.controls.enabled = true;
      e.stopPropagation();
    }
  }
  function onKey(e) {
    if (e.target.closest && e.target.closest('input, textarea')) return;
    if (e.key === 'Escape') { if (drag) endDrag(false); else select(null); }
    if (e.key === 'r' || e.key === 'R') rotateSelected(e.shiftKey ? -STEP : STEP);
  }
  host.addEventListener('pointerdown', onDown, true);
  host.addEventListener('pointermove', onMove, true);
  host.addEventListener('pointerup', onUp, true);
  host.addEventListener('pointercancel', () => { endDrag(false); pending = null; stage.controls.enabled = true; }, true);
  window.addEventListener('keydown', onKey);

  async function post(path) {
    const res = await fetch(`/api/scans/${encodeURIComponent(scanId)}/${path}`, { method: 'POST' });
    const out = await res.json();
    if (!res.ok) { toast?.(out.detail || 'failed', 'bad'); return; }
    applyServer(out);
  }

  return {
    root, build, select, setBoxes, rotateSelected, setLook, setTint,
    sync: applyServer,
    /** Show a colour on an object without saving it (live preview while picking); null = its saved colour. */
    preview(id, hex) { const it = items.get(id); if (it) paint(it, hex === null ? undefined : hex); },
    get look() { return look; },
    undo: () => post('undo'),
    reset: () => post('reset'),
    get selected() { return selected; },
    focusBox(id) {
      const it = items.get(id);
      return it ? new THREE.Box3().setFromObject(it.pick) : null;
    },
    dispose() {
      host.removeEventListener('pointerdown', onDown, true);
      host.removeEventListener('pointermove', onMove, true);
      host.removeEventListener('pointerup', onUp, true);
      window.removeEventListener('keydown', onKey);
      tip.remove();
      disposeTree(root);
    },
  };
}

function numberSprite(text, unit) {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const g = c.getContext('2d');
  g.fillStyle = '#FF8A3D';
  g.beginPath(); g.arc(32, 32, 29, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#1A0D04';
  g.font = '800 32px "JetBrains Mono", ui-monospace, monospace';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText(text, 32, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true }));
  s.scale.setScalar(0.2 * unit);
  s.renderOrder = 10;
  return s;
}
