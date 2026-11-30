// Shared three.js helpers for the live preview and the viewer.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { PLYLoader } from 'three/addons/loaders/PLYLoader.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export { THREE };

export const COLORS = {
  bg: 0x111a1e,
  scanned: 0x4fd1c5,
  missing: 0xff8a3d,
  weak: 0xf2c14e,
  box: 0xf4f1e8,
  path: 0xdbe7ea,
  grid: 0x2b3b41,
  gridMinor: 0x1c282d,
};

export function createStage(host) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: false });
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
  renderer.localClippingEnabled = true;   // for the ceiling cut-away
  host.appendChild(renderer.domElement);
  renderer.domElement.style.display = 'block';

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(COLORS.bg);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445055, 1.6));
  // shading for the simple-shapes view (the scanned mesh is unlit and ignores it)
  const sun = new THREE.DirectionalLight(0xffffff, 1.1);
  sun.position.set(3, 6, 2);
  scene.add(sun);

  const camera = new THREE.PerspectiveCamera(55, 1, 0.01, 500);
  camera.position.set(4, 4, 6);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;

  const grid = new THREE.GridHelper(20, 40, COLORS.grid, COLORS.gridMinor);
  grid.material.transparent = true;
  grid.material.opacity = 0.7;
  scene.add(grid);

  const resize = () => {
    const w = host.clientWidth || 1;
    const h = host.clientHeight || 1;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = '100%';
    renderer.domElement.style.height = '100%';
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(host);
  resize();
  // Only draw while on screen: on a phone the 3D pane sits below the camera view while you scan,
  // and drawing it anyway would steal time from the camera guidance.
  let onScreen = true;
  if ('IntersectionObserver' in window) {
    new IntersectionObserver((entries) => { onScreen = entries.some((e) => e.isIntersecting); }).observe(host);
  }
  renderer.setAnimationLoop(() => {
    if (!onScreen || document.hidden) return;
    controls.update();
    renderer.render(scene, camera);
  });

  function fitTo(box, mode = 'angle') {
    if (!box || box.isEmpty()) return;
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 0.5);
    const dist = radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.9;
    if (mode === 'top') {
      camera.position.set(center.x, center.y + dist * 1.1, center.z + 0.001);
    } else {
      camera.position.set(center.x + dist * 0.55, center.y + dist * 0.62, center.z + dist * 0.62);
    }
    camera.near = Math.max(0.005, radius / 500);
    camera.far = radius * 50;
    camera.updateProjectionMatrix();
    controls.target.copy(center);
    controls.update();
  }

  function scaleGrid(unit) {
    // 0.5-unit cells; for relative-scale scans unit tracks the room size.
    grid.scale.setScalar(unit);
  }

  return { scene, camera, controls, renderer, grid, fitTo, scaleGrid };
}

export function loadPoints(url, pointSize) {
  return new Promise((resolve, reject) => {
    new PLYLoader().load(url, (geom) => {
      const mat = new THREE.PointsMaterial({ size: pointSize, vertexColors: geom.hasAttribute('color'), sizeAttenuation: true });
      const pts = new THREE.Points(geom, mat);
      pts.name = 'points';
      resolve(pts);
    }, undefined, reject);
  });
}

// glTF vertex colours are linear by spec, but the exporter stores the camera's sRGB values.
function srgbVertexColors(geom) {
  const attr = geom.getAttribute('color');
  if (!attr) return;
  const n = attr.count;
  const out = new Float32Array(n * 3);
  const c = new THREE.Color();
  for (let i = 0; i < n; i++) {
    c.setRGB(attr.getX(i), attr.getY(i), attr.getZ(i), THREE.SRGBColorSpace);
    out[i * 3] = c.r; out[i * 3 + 1] = c.g; out[i * 3 + 2] = c.b;
  }
  geom.setAttribute('color', new THREE.BufferAttribute(out, 3));
}

export function loadMesh(url) {
  return new Promise((resolve, reject) => {
    new GLTFLoader().load(url, (gltf) => {
      const root = gltf.scene;
      root.traverse((o) => {
        if (o.isMesh) {
          srgbVertexColors(o.geometry);
          // Scanned colours already contain the room's lighting, so show them as captured.
          o.material = new THREE.MeshBasicMaterial({ vertexColors: o.geometry.hasAttribute('color'), side: THREE.DoubleSide });
        }
      });
      root.name = 'mesh';
      resolve(root);
    }, undefined, reject);
  });
}

/** 3D coverage: orange cubes where nobody has looked yet (frontier), amber where a surface
 *  was only seen from one angle. Sampled from the backend's voxel grid. */
export function coverageOverlay(cov) {
  const group = new THREE.Group();
  group.name = 'coverage';
  const vx = cov && cov.voxels;
  if (!vx) return group;
  const size = (vx.size || 0.1) * 0.7;
  const add = (list, color, opacity) => {
    if (!list || !list.length) return;
    const geom = new THREE.BoxGeometry(size, size, size);
    const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
    const inst = new THREE.InstancedMesh(geom, mat, list.length);
    const m4 = new THREE.Matrix4();
    list.forEach((p, i) => { m4.makeTranslation(p[0], p[1], p[2]); inst.setMatrixAt(i, m4); });
    group.add(inst);
  };
  add(vx.frontier, COLORS.missing, 0.5);
  add(vx.weak, COLORS.weak, 0.32);
  return group;
}

/** The next view the scanner recommends: a ring at the target and a line from the camera. */
export function targetMarker(from, to, unit = 1) {
  const group = new THREE.Group();
  group.name = 'target';
  if (!from || !to) return group;
  const a = new THREE.Vector3(...from);
  const b = new THREE.Vector3(...to);
  const line = new THREE.BufferGeometry().setFromPoints([a, b]);
  group.add(new THREE.Line(line, new THREE.LineDashedMaterial({ color: COLORS.missing, dashSize: 0.08 * unit, gapSize: 0.05 * unit })));
  group.children[0].computeLineDistances();
  const ring = new THREE.Mesh(new THREE.TorusGeometry(0.14 * unit, 0.025 * unit, 8, 32),
    new THREE.MeshBasicMaterial({ color: COLORS.missing }));
  ring.position.copy(b);
  ring.lookAt(a);
  group.add(ring);
  return group;
}

/** Path the camera took, with a small frustum per keyframe; the newest one highlighted. */
export function cameraPath(cams, size = 0.15) {
  const group = new THREE.Group();
  group.name = 'cameras';
  if (!cams || !cams.length) return group;
  const line = new THREE.BufferGeometry().setFromPoints(cams.map((c) => new THREE.Vector3(...c.position)));
  group.add(new THREE.Line(line, new THREE.LineBasicMaterial({ color: COLORS.path, transparent: true, opacity: 0.5 })));
  cams.forEach((c, i) => {
    const latest = i === cams.length - 1;
    group.add(frustum(c, latest ? size * 1.6 : size, latest ? COLORS.scanned : COLORS.path, latest ? 1 : 0.55));
  });
  return group;
}

function frustum(c, size, color, opacity) {
  const o = new THREE.Vector3(...c.position);
  const f = new THREE.Vector3(...c.forward).normalize();
  const u = new THREE.Vector3(...c.up).normalize();
  const r = new THREE.Vector3().crossVectors(f, u).normalize();
  const hh = Math.tan(THREE.MathUtils.degToRad(c.fov_y / 2)) * size;
  const hw = hh * c.aspect;
  const corner = (sx, sy) => o.clone().addScaledVector(f, size).addScaledVector(r, sx * hw).addScaledVector(u, sy * hh);
  const k = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
  const pts = [];
  for (let i = 0; i < 4; i++) pts.push(o, k[i], k[i], k[(i + 1) % 4]);
  const g = new THREE.BufferGeometry().setFromPoints(pts);
  return new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }));
}

// ------------------------------------------------------------------ simple shapes ("blockout")

const shapeMats = new Map();
function shapeMat(hex) {
  if (!shapeMats.has(hex)) shapeMats.set(hex, new THREE.MeshLambertMaterial({ color: new THREE.Color(hex) }));
  return shapeMats.get(hex).clone();
}
const EDGE = new THREE.LineBasicMaterial({ color: 0x0b1012, transparent: true, opacity: 0.45 });

function solid(geom, hex) {
  const g = new THREE.Group();
  const m = new THREE.Mesh(geom, shapeMat(hex));
  m.userData.base = hex;          // its own colour (for "colour by object" on/off)
  g.add(m);
  g.add(new THREE.LineSegments(new THREE.EdgesGeometry(geom, 25), EDGE.clone()));
  return g;
}

/** Clearly different colours, one per object. */
export const OBJECT_PALETTE = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#42d4f4', '#f032e6',
  '#bfef45', '#fabed4', '#469990', '#dcbeff', '#9a6324', '#fffac8', '#800000', '#aaffc3', '#808000'];

/** One object as its simple shapes, around its anchor (same frame as its scanned model). */
export function shapeObject(o) {
  const group = new THREE.Group();
  group.name = 'shape';
  for (const p of o.primitives || []) {
    const geom = p.type === 'cylinder'
      ? new THREE.CylinderGeometry(p.radius, p.radius, p.size[1], 32)
      : new THREE.BoxGeometry(p.size[0], p.size[1], p.size[2]);
    const g = solid(geom, p.color || o.color || '#999999');
    g.position.set(p.center[0], p.center[1], p.center[2]);
    g.rotation.y = THREE.MathUtils.degToRad(p.yaw_deg || 0);
    if (p.inferred) { g.children[0].material.transparent = true; g.children[0].material.opacity = 0.65; }
    group.add(g);
  }
  return group;
}

/** The room as simple shapes: a floor slab and one slab per wall. */
export function shapeRoom(b) {
  const group = new THREE.Group();
  group.name = 'room_shapes';
  if (!b) return group;
  const poly = b.floor.polygon;
  const xs = poly.map((p) => p[0]), zs = poly.map((p) => p[1]);
  const [x0, x1, z0, z1] = [Math.min(...xs), Math.max(...xs), Math.min(...zs), Math.max(...zs)];
  const t = b.floor.thickness || 0.05;
  const floor = solid(new THREE.BoxGeometry(x1 - x0, t, z1 - z0), b.floor.color);
  floor.position.set((x0 + x1) / 2, -t / 2, (z0 + z1) / 2);
  group.add(floor);
  for (const w of b.walls || []) {
    const [ax, az] = w.start, [bx, bz] = w.end;
    const L = Math.hypot(bx - ax, bz - az) + 2 * w.thickness;
    const g = solid(new THREE.BoxGeometry(L, w.height, w.thickness), w.color);
    g.rotation.y = -Math.atan2(bz - az, bx - ax);
    g.position.set((ax + bx) / 2 + w.outward[0] * w.thickness / 2, w.height / 2, (az + bz) / 2 + w.outward[2] * w.thickness / 2);
    group.add(g);
  }
  return group;
}

/** Room + every object as simple shapes at their current placement (scan page preview). */
export function blockoutScene(b, objs) {
  const group = shapeRoom(b);
  for (const o of objs || []) {
    const s = shapeObject(o);
    const p = o.placement || { anchor: o.anchor, rotation_deg: 0 };
    s.position.set(...p.anchor);
    s.rotation.y = THREE.MathUtils.degToRad(p.rotation_deg || 0);
    group.add(s);
  }
  group.name = 'blockout';
  return group;
}

/** Dollhouse view: hide everything above height y (null shows it all again). */
export function cutAway(obj, y) {
  if (!obj) return;
  const planes = y == null ? null : [new THREE.Plane(new THREE.Vector3(0, -1, 0), y)];
  obj.traverse((o) => {
    if (!o.material) return;
    (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { m.clippingPlanes = planes; m.needsUpdate = true; });
  });
}

/** Height to cut at so the ceiling is gone but the walls still show. */
export function cutHeight(room, unit = 1) {
  if (!room || !room.height) return null;
  return Math.max(0.5 * room.height, Math.min(room.height - 0.3 * unit, 2.1 * unit));
}

/** One box per object found in the room, with its number above it (scene.json "objects"). */
export function objectBoxes(objs, unit = 1) {
  const group = new THREE.Group();
  group.name = 'objects';
  if (!objs || !objs.length) return group;
  objs.forEach((o) => {
    const [sx, sy, sz] = o.size;
    const item = new THREE.Group();
    item.userData.id = o.id;
    item.position.set(o.center[0], o.center[1], o.center[2]);
    item.rotation.y = THREE.MathUtils.degToRad(o.yaw_deg || 0);
    const edges = new THREE.EdgesGeometry(new THREE.BoxGeometry(sx, sy, sz));
    const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color: COLORS.box, transparent: true, opacity: 0.95 }));
    item.add(line);
    const fill = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz),
      new THREE.MeshBasicMaterial({ color: COLORS.box, transparent: true, opacity: 0.06, depthWrite: false }));
    item.add(fill);
    const label = numberSprite(String(parseInt(o.id.split('_')[1], 10)), unit);
    label.position.set(0, sy / 2 + 0.13 * unit, 0);
    item.add(label);
    group.add(item);
  });
  return group;
}

/** Highlight one object's box (others dimmed); id null resets. */
export function highlightObject(group, id) {
  if (!group) return;
  group.children.forEach((item) => {
    const on = id == null || item.userData.id === id;
    item.children.forEach((c) => {
      if (c.isLineSegments) { c.material.color.set(id != null && on ? COLORS.missing : COLORS.box); c.material.opacity = on ? 0.95 : 0.25; }
      if (c.isMesh) c.material.opacity = id != null && on ? 0.16 : on ? 0.06 : 0.02;
    });
  });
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

export function disposeTree(obj) {
  obj.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => { m.map?.dispose(); m.dispose(); });
  });
}

export function boxOf(obj) {
  return new THREE.Box3().setFromObject(obj);
}
