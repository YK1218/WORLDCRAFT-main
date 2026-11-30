import { createStage, loadPoints, loadMesh, coverageOverlay, cameraPath, objectBoxes, highlightObject, cutAway, cutHeight, disposeTree, boxOf, shapeRoom, THREE } from './scene3d.js';
import { createArranger } from './arrange.js';

const $ = (id) => document.getElementById(id);
const stage = createStage($('stage3d'));
const layers = { mesh: null, points: null, cams: null, coverage: null, objects: null, shapes: null };
let selected = null;
let current = null;
let arranger = null;   // drag & drop, when the scan has movable objects

let toastTimer = 0;
function toast(text, kind = 'ok') {
  const t = $('toast');
  t.textContent = text;
  t.dataset.kind = kind;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 2600);
}

function setLayer(name, obj) {
  if (layers[name]) {
    stage.scene.remove(layers[name]);
    disposeTree(layers[name]);
  }
  layers[name] = obj;
  if (obj) stage.scene.add(obj);
}

function syncToggles() {
  document.querySelectorAll('.toggle[data-layer]').forEach((b) => {
    const name = b.dataset.layer;
    if (name === 'grid') {
      stage.grid.visible = b.getAttribute('aria-pressed') === 'true';
      return;
    }
    const obj = layers[name];
    b.disabled = !obj;
    const on = b.getAttribute('aria-pressed') === 'true';
    if (name === 'objects' && arranger) { obj.visible = true; arranger.setBoxes(on); return; }
    if (obj) obj.visible = on;
  });
}

document.querySelectorAll('.toggle[data-layer]').forEach((b) => {
  b.addEventListener('click', () => {
    b.setAttribute('aria-pressed', String(b.getAttribute('aria-pressed') !== 'true'));
    syncToggles();
  });
});
$('fitBtn').addEventListener('click', () => fit('angle'));
$('estBtn').addEventListener('click', () => {
  const on = $('estBtn').getAttribute('aria-pressed') !== 'true';
  $('estBtn').setAttribute('aria-pressed', String(on));
  markEstimated(on);
});
if (window.matchMedia('(max-width: 860px)').matches) $('infoMore').open = false;

function estimatedFloor() {
  let found = null;
  layers.mesh?.traverse((o) => { if (o.isMesh && /estimated_floor/.test(o.name + (o.parent?.name || ''))) found = o; });
  return found;
}

function markEstimated(on) {
  const est = estimatedFloor();
  if (est) est.material.color.set(on ? 0xff8a3d : 0xffffff);
}
$('topBtn').addEventListener('click', () => fit('top'));
$('ceilBtn').addEventListener('click', () => {
  const on = $('ceilBtn').getAttribute('aria-pressed') !== 'true';
  $('ceilBtn').setAttribute('aria-pressed', String(on));
  applyCut();
});

function applyCut() {
  const show = $('ceilBtn').getAttribute('aria-pressed') === 'true';
  const y = show || !current ? null : cutHeight(current.room, unitOf(current));
  cutAway(layers.mesh, y);
  cutAway(layers.points, y);
  cutAway(layers.shapes, y);
  if (arranger) cutAway(layers.objects, y);
}

// Looks: Shapes (all simple figures) · Clean (figure walls/floor + scanned objects) · Scan (all scanned).
// Same objects in the same places; only how they are drawn changes.
document.querySelectorAll('[data-look]').forEach((b) => b.addEventListener('click', () => setLook(b.dataset.look)));
$('tintBtn').addEventListener('click', () => {
  const on = $('tintBtn').getAttribute('aria-pressed') !== 'true';
  $('tintBtn').setAttribute('aria-pressed', String(on));
  arranger?.setTint(on);
});

async function setLook(look) {
  document.querySelectorAll('[data-look]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.look === look)));
  const roomShapes = look !== 'scan' && !!layers.shapes;
  document.querySelector('.toggle[data-layer="mesh"]').setAttribute('aria-pressed', String(!roomShapes));
  if (layers.shapes) layers.shapes.visible = roomShapes;
  syncToggles();
  if (arranger) {
    await arranger.setLook(look === 'shapes' ? 'shapes' : 'scan');
    arranger.setTint($('tintBtn').getAttribute('aria-pressed') === 'true');
    applyCut();
  }
}

$('undoBtn').addEventListener('click', () => arranger?.undo());
$('resetBtn').addEventListener('click', () => arranger?.reset());
$('rotLeft').addEventListener('click', () => arranger?.rotateSelected(-15));
$('rotRight').addEventListener('click', () => arranger?.rotateSelected(15));

function onArrangeSelect(id) {
  selected = id;
  document.querySelectorAll('.obj-row').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.id === id)));
  const o = id && (current.objects || []).find((x) => x.id === id);
  $('selCard').hidden = !o;
  if (!o) return;
  $('selTitle').textContent = `#${parseInt(o.id.split('_')[1], 10)} ${o.label || o.shape_hint.split(' (')[0]}`;
  const on = (current.relationships || []).find((r) => r.subject === o.id && r.predicate === 'on');
  const size = o.size.map((v) => v.toFixed(2)).join(' × ') + (current.metric ? ' m' : '');
  $('selSub').textContent = `${size}${on ? ` · on ${on.object === 'floor' ? 'the floor' : `#${parseInt(on.object.split('_')[1], 10)}`}` : ''}${o.moved ? ' · moved' : ''}`;
  const painted = o.appearance && o.appearance.color;
  const hex = painted || o.color || '#888888';
  $('colorPick').value = hex;
  $('colorHex').textContent = painted ? hex : 'as scanned';
  $('colorReset').disabled = !painted;
  document.querySelectorAll('.swatch').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.hex === painted)));
}

// ------------------------------------------------------------------ colours (click an object, pick a colour)
const SWATCHES = [
  ['#1f2a44', 'navy'], ['#3b5bb5', 'royal blue'], ['#1f7a78', 'teal'], ['#2e8b57', 'emerald'], ['#9caf88', 'sage'],
  ['#d4a017', 'mustard'], ['#b7472a', 'rust'], ['#800020', 'burgundy'], ['#d4a5a5', 'dusty pink'],
  ['#f1e6cf', 'cream'], ['#8a8a8a', 'grey'], ['#36454f', 'charcoal'], ['#1c1c1e', 'black'],
  ['#b48a5a', 'oak'], ['#5c4033', 'walnut'],
];
$('swatches').innerHTML = SWATCHES.map(([hex, name]) =>
  `<button class="swatch" data-hex="${hex}" title="${name}" aria-label="${name}" style="--c:${hex}"></button>`).join('');
$('swatches').addEventListener('click', (e) => {
  const b = e.target.closest('.swatch');
  if (b && selected) setColor(selected, b.dataset.hex);
});
$('colorPick').addEventListener('input', () => { if (selected) arranger?.preview(selected, $('colorPick').value); });
$('colorPick').addEventListener('change', () => { if (selected) setColor(selected, $('colorPick').value); });
$('colorReset').addEventListener('click', () => { if (selected) setColor(selected, null); });
$('removeBtn').addEventListener('click', async () => {
  if (!selected || !current) return;
  const id = selected;
  const out = await postJSON(`/api/scans/${encodeURIComponent(current.id)}/remove`, { id });
  if (!out) return;
  if (!out.ok) { toast(`Can't remove it: ${Object.values(out.reasons)[0]}`, 'bad'); return; }
  await arranger.sync(out);
  toast(`Removed #${parseInt(id.split('_')[1], 10)} · Undo brings it back`, 'ok');
});

async function postJSON(url, body) {
  try {
    const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const out = await res.json();
    if (!res.ok) throw new Error(out.detail || res.status);
    return out;
  } catch (err) {
    toast(`Not saved: ${err.message}`, 'bad');
    return null;
  }
}

async function setColor(id, hex) {
  const out = await postJSON(`/api/scans/${encodeURIComponent(current.id)}/appearance`, { id, color: hex });
  if (!out) { arranger?.preview(id, null); return; }
  await arranger.sync(out);
  onArrangeSelect(id);
}

// ------------------------------------------------------------------ chat: tell the room what to change
const CHIPS = ['make the bed navy', 'paint this walnut', 'put the kettle on the chowki', 'move it left 20 cm', 'turn it 90°', 'undo'];
function chatLine(text, who) {
  const li = document.createElement('li');
  li.className = `chat-msg chat-${who}`;
  li.textContent = text;
  $('chatLog').appendChild(li);
  $('chatLog').scrollTop = $('chatLog').scrollHeight;
  return li;
}
function resetChat() {
  $('chatLog').innerHTML = '';
  $('chatChips').innerHTML = CHIPS.map((c) => `<button type="button" class="chip">${c}</button>`).join('');
}
$('chatChips').addEventListener('click', (e) => {
  const b = e.target.closest('.chip');
  if (!b) return;
  $('chatInput').value = b.textContent;
  $('chatInput').focus();
});
$('chat').addEventListener('submit', async (e) => {
  e.preventDefault();
  const msg = $('chatInput').value.trim();
  if (!msg || !current) return;
  $('chatInput').value = '';
  $('chatChips').innerHTML = '';
  chatLine(msg, 'me');
  const wait = chatLine('…', 'bot');
  $('chatSend').disabled = true;
  const fwd = stage.camera.getWorldDirection(new THREE.Vector3());
  const out = await postJSON(`/api/scans/${encodeURIComponent(current.id)}/chat`,
    { message: msg, selected, camera: { forward: [fwd.x, fwd.y, fwd.z] } });
  $('chatSend').disabled = false;
  if (!out) { wait.textContent = 'The server didn\'t answer.'; return; }
  wait.textContent = out.reply;
  if (out.changed) await arranger.sync(out);
  if (out.focus && current.objects.some((o) => o.id === out.focus)) { arranger.select(out.focus); }
  if (out.open_upload) openAdd(out.open_upload.kind);
});
// typing in the chat must not turn the selected object (R) or drop it (Esc)
$('chatInput').addEventListener('keydown', (e) => e.stopPropagation());

// ------------------------------------------------------------------ add furniture from a product photo
let addBlob = null;
function openAdd(kind = 'auto') {
  if (!current) return;
  addBlob = null;
  $('addForm').reset();
  $('addKind').value = [...$('addKind').options].some((o) => o.value === kind) ? kind : 'auto';
  $('addPreview').hidden = true;
  $('addDropText').hidden = false;
  $('addStatus').textContent = '';
  $('addGo').disabled = true;
  $('addDlg').showModal();
}
function takeImage(blob) {
  if (!blob || !blob.type.startsWith('image/')) { $('addStatus').textContent = 'That isn\'t an image.'; return; }
  addBlob = blob;
  const url = URL.createObjectURL(blob);
  $('addPreview').src = url;
  $('addPreview').hidden = false;
  $('addDropText').hidden = true;
  $('addGo').disabled = false;
  $('addStatus').textContent = '';
}
$('addBtn').addEventListener('click', () => openAdd());
$('addCancel').addEventListener('click', () => $('addDlg').close());
$('addFile').addEventListener('change', () => takeImage($('addFile').files[0]));
$('addDrop').addEventListener('dragover', (e) => { e.preventDefault(); $('addDrop').dataset.over = 'true'; });
$('addDrop').addEventListener('dragleave', () => { delete $('addDrop').dataset.over; });
$('addDrop').addEventListener('drop', (e) => {
  e.preventDefault();
  delete $('addDrop').dataset.over;
  takeImage(e.dataTransfer.files[0]);
});
document.addEventListener('paste', (e) => {
  if (!$('addDlg').open) return;
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/'));
  if (item) { e.preventDefault(); takeImage(item.getAsFile()); }
});
$('addForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (!addBlob || !current) return;
  const q = new URLSearchParams();
  if ($('addName').value.trim()) q.set('name', $('addName').value.trim());
  q.set('kind', $('addKind').value);
  for (const [k, id] of [['w', 'addW'], ['d', 'addD'], ['h', 'addH']]) if ($(id).value) q.set(k, $(id).value);
  $('addGo').disabled = true;
  $('addStatus').textContent = 'Cutting out the product, building its 3D model and finding a spot…';
  try {
    const res = await fetch(`/api/scans/${encodeURIComponent(current.id)}/products?${q}`, {
      method: 'POST', headers: { 'Content-Type': addBlob.type || 'image/jpeg' }, body: addBlob });
    const out = await res.json();
    if (!res.ok) throw new Error(out.detail || res.status);
    $('addDlg').close();
    await arranger.sync(out);
    const p = out.product;
    arranger.select(p.id);   // selected (orange box), camera stays where you put it
    const [w, d, h] = p.size_m.map((v) => v.toFixed(2));
    toast(`Added #${parseInt(p.id.split('_')[1], 10)} ${p.label} · ${w} × ${d} × ${h} m, ${p.placed}`, 'ok');
    chatLine(`Added ${p.label} (${w} × ${d} × ${h} m) ${p.placed}. Cut out with ${p.mask}; ${p.relief}. `
      + 'Drag it, turn it with R, or say “make it oak”.', 'bot');
  } catch (err) {
    $('addStatus').textContent = `Couldn't add it: ${err.message}`;
    $('addGo').disabled = false;
  }
});

function onArrangeChange(scene, out) {
  current = scene;
  renderObjects(scene);
  if (selected && !scene.objects.some((o) => o.id === selected)) selected = null;
  onArrangeSelect(selected);
  applyCut();   // newly added objects get the ceiling cut-away too
  $('undoBtn').disabled = !!out && out.edits === 0;   // moves don't report a count; undo/reset do
  $('infoTitle').textContent = `${scene.id} · ${scene.revision}`;
}

const unitOf = (meta) => (meta.metric ? 1 : Math.max(0.01, Math.hypot(meta.room.width, meta.room.depth, meta.room.height) / 6));

function fit(mode) {
  const target = (layers.shapes?.visible && layers.shapes) || (layers.mesh?.visible && layers.mesh) || layers.points || layers.mesh;
  if (target) stage.fitTo(boxOf(target), mode);
}

async function loadList() {
  const list = $('scanList');
  let scans = [];
  try {
    scans = await (await fetch('/api/scans')).json();
  } catch {
    $('listEmpty').textContent = 'Backend not reachable.';
    $('listEmpty').hidden = false;
    return [];
  }
  $('listEmpty').hidden = scans.length > 0;
  for (const s of scans) {
    const a = document.createElement('a');
    a.className = 'scan-item';
    a.href = `/viewer?scan=${encodeURIComponent(s.id)}`;
    a.dataset.id = s.id;
    const r = s.room;
    const dims = r ? `${r.width} × ${r.depth} × ${r.height}${r.units === 'm' ? ' m' : ''}` : '';
    a.innerHTML = `${s.thumb ? `<img src="${s.thumb}" alt="">` : '<span class="ph"></span>'}
      <span><strong>${s.id}</strong>
      <span class="tag ${s.final ? 'tag-final' : 'tag-draft'}">${s.final ? 'Built' : 'Preview only'}</span>
      <small>${dims}</small></span>`;
    a.addEventListener('click', (e) => {
      e.preventDefault();
      history.pushState(null, '', a.href);
      open(s.id);
    });
    list.appendChild(a);
  }
  return scans;
}

async function open(id) {
  document.querySelectorAll('.scan-item').forEach((el) => el.setAttribute('aria-current', String(el.dataset.id === id)));
  const msg = $('stageMsg');
  msg.hidden = false;
  msg.textContent = 'Loading…';
  let meta;
  try {
    const res = await fetch(`/api/scans/${encodeURIComponent(id)}`);
    if (!res.ok) throw new Error((await res.json()).detail || res.status);
    meta = await res.json();
  } catch (err) {
    msg.textContent = `Could not open this scan: ${err.message}`;
    return;
  }
  current = meta;
  if (arranger) { stage.scene.remove(arranger.root); arranger.dispose(); arranger = null; layers.objects = null; }
  ['mesh', 'points', 'cams', 'coverage', 'objects', 'shapes'].forEach((k) => setLayer(k, null));
  selected = null;
  $('selCard').hidden = true;
  const editable = !!(meta.files.room_static && meta.objects?.length && meta.objects[0].placement);

  const base = `/scans/${encodeURIComponent(id)}/`;
  const v = `?v=${encodeURIComponent(meta.updated || '')}`;
  const unit = unitOf(meta);
  stage.scaleGrid(unit);

  const tasks = [];
  // Editable scans: the room without its objects, plus every object as its own movable model.
  const roomFile = editable ? meta.files.room_static : meta.files.mesh;
  if (roomFile) tasks.push(loadMesh(base + roomFile + v).then((m) => setLayer('mesh', m)));
  const shapes = editable && !!meta.blockout;
  if (shapes) setLayer('shapes', shapeRoom(meta.blockout));
  if (editable) {
    arranger = createArranger({ stage, scanId: meta.id, scene: meta, unit, onChange: onArrangeChange,
                                onSelect: onArrangeSelect, toast, look: shapes ? 'shapes' : 'scan' });
    tasks.push(arranger.build().then(() => setLayer('objects', arranger.root)));
  }
  const ply = meta.files.points || meta.files.preview;
  if (ply) tasks.push(loadPoints(base + ply + v, unit * 0.01).then((p) => setLayer('points', p)));
  const results = await Promise.allSettled(tasks);
  const failed = results.filter((r) => r.status === 'rejected');
  setLayer('cams', cameraPath(meta.cameras, unit * 0.15));
  setLayer('coverage', coverageOverlay(meta.coverage));
  if (!editable) setLayer('objects', objectBoxes(meta.objects, unit));

  // Default view: the solid mesh when there is one, otherwise the points; ceiling cut away.
  const pressed = { mesh: !!layers.mesh && !shapes, points: !layers.mesh && !shapes, cams: false, coverage: false, objects: !shapes };
  $('ceilBtn').setAttribute('aria-pressed', 'false');
  applyCut();
  document.querySelectorAll('.toggle[data-layer]').forEach((b) => {
    if (b.dataset.layer in pressed) b.setAttribute('aria-pressed', String(pressed[b.dataset.layer]));
  });
  syncToggles();
  fit('angle');
  $('estBtn').disabled = !estimatedFloor();
  $('estBtn').setAttribute('aria-pressed', 'false');

  msg.hidden = !!(layers.mesh || layers.points || layers.shapes);
  $('lookSeg').hidden = !shapes;
  $('tintBtn').hidden = !editable;
  $('tintBtn').setAttribute('aria-pressed', 'false');
  document.querySelectorAll('[data-look]').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.look === 'shapes')));
  if (layers.shapes) layers.shapes.visible = shapes;
  $('undoBtn').hidden = $('resetBtn').hidden = $('arrangeHint').hidden = $('addBtn').hidden = $('chat').hidden = !editable;
  resetChat();
  $('undoBtn').disabled = !(meta.edits || []).length;
  if (!layers.mesh && !layers.points) msg.textContent = failed.length ? 'The model files could not be loaded.' : 'This scan has no model yet.';
  $('toolbar').hidden = false;
  renderInfo(meta);
}

function renderInfo(meta) {
  const r = meta.room;
  const cov = meta.coverage || {};
  $('info').hidden = false;
  $('infoKind').textContent = meta.final ? 'Built model' : 'Live preview (not built yet)';
  $('infoTitle').textContent = meta.id;
  $('infoDims').textContent = r ? `${r.width} × ${r.depth} × ${r.height} ${r.units === 'm' ? 'm' : 'rel.'}` : '';
  const rows = [
    ['Scanned', cov.percent != null ? `${cov.percent}% of surfaces seen well (${cov.frontier || 0} unscanned spots, toggle "Unscanned areas")` : '–'],
    ['Mesh', meta.mesh ? `${meta.mesh.faces.toLocaleString()} triangles` : 'none'],
    ['Estimated', meta.mesh?.estimated_floor ? `${meta.mesh.estimated_floor} ${meta.metric ? 'm²' : 'units²'} of floor the camera never saw, filled flat` : 'nothing'],
    ['Points', meta.points?.toLocaleString() ?? '–'],
    ['Capture', meta.capture?.mode === 'quick' ? `quick scan from the ${meta.capture.spot || 'middle'} of the room${meta.capture.reconstruction ? `, ${meta.capture.reconstruction}` : ''}`
      : meta.capture?.mode === 'photos' ? `${meta.keyframes} uploaded photos, one pass` : 'walk-around'],
    ['Cleaned', [meta.masks?.share_percent ? `masked ${Object.entries(meta.masks.share_percent).filter(([, v]) => v > 0).map(([k, v]) => `${k} ${v}%`).join(', ') || 'nothing found'}` : null,
      meta.depth_filter?.kept_percent != null ? `${meta.depth_filter.kept_percent}% of depth kept after edge / agreement checks` : null].filter(Boolean).join('; ') || 'no'],
    ['Objects', `${(meta.objects || []).length} found, separated by ${meta.segmentation?.method || 'geometry'}${meta.segmentation?.split ? ` (${meta.segmentation.split} split by SAM)` : ''}${(meta.objects || []).some((o) => o.label) ? '' : '; unlabelled, photos ready for a vision model'}`],
    ['Frames', `${meta.frames_used} of ${meta.keyframes} keyframes fused${meta.skipped_frames ? `, ${meta.skipped_frames} dropped (tracking lost)` : ''}`],
    ['Model', `${(meta.model || '').split('/').pop()}${meta.engine === 'mock' ? ' (simulated)' : ''}`],
    ['Scale', meta.metric ? 'meters' : 'relative (use a metric model for meters)'],
  ];
  $('infoKv').innerHTML = rows.map(([k, v2]) => `<dt>${k}</dt><dd>${v2}</dd>`).join('');
  const base = `/scans/${encodeURIComponent(meta.id)}/`;
  const files = [
    ['mesh', 'Mesh .glb'], ['glb', 'Points + cameras .glb'], ['points', 'Points .ply'], ['preview', 'Preview .ply'],
    ['segmented', 'Room + objects .glb'], ['blockout', 'Shapes .glb'], ['objects_sheet', 'Object photos'],
  ].filter(([k]) => meta.files[k] && !(k === 'preview' && meta.files.points));
  $('downloads').innerHTML = files.map(([k, label]) => `<a href="${base}${meta.files[k]}" download>${label}</a>`).join('')
    + `<a href="${base}scene.json" download>scene.json</a>`
    + (meta.final ? '' : `<a href="/?scan=${encodeURIComponent(meta.id)}">Continue scanning</a>`);
  renderObjects(meta);
}

function renderObjects(meta) {
  const objs = meta.objects || [];
  $('objMore').hidden = !objs.length;
  $('objTitle').textContent = `Objects (${objs.length})`;
  const rel = {};
  (meta.relationships || []).forEach((r) => { (rel[r.subject] ||= []).push(r); });
  const name = (id) => (id.startsWith('obj_') ? `#${parseInt(id.split('_')[1], 10)}` : id.replace('_', ' '));
  const base = `/scans/${encodeURIComponent(meta.id)}/`;
  $('objList').innerHTML = objs.map((o) => {
    const num = parseInt(o.id.split('_')[1], 10);
    const where = (rel[o.id] || []).filter((r) => r.predicate !== 'next_to').map((r) => `${r.predicate.replace('_', ' ')} ${name(r.object)}`).join(', ');
    const size = o.size.map((v) => v.toFixed(2)).join(' × ') + (meta.metric ? ' m' : '');
    const img = o.crop ? `<img src="${base}${o.crop}" alt="" loading="lazy">` : '<span class="ph"></span>';
    const dot = o.appearance && o.appearance.color ? `<i class="paint-dot" style="--c:${o.appearance.color}" title="painted ${o.appearance.color}"></i>` : '';
    return `<li><button class="obj-row" data-id="${o.id}">${img}<span><b>${num}. ${o.label || o.shape_hint.split(' (')[0]}${dot}</b>
      <small>${size}${where ? ` · ${where}` : ''}</small></span></button></li>`;
  }).join('');
  $('objList').querySelectorAll('.obj-row').forEach((b) => b.addEventListener('click', () => selectObject(b.dataset.id)));
}

function selectObject(id, keep = false) {
  selected = selected === id && !keep ? null : id;
  if (arranger) arranger.select(selected); else highlightObject(layers.objects, selected);
  document.querySelectorAll('.obj-row').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.id === selected)));
  const o = selected && (current.objects || []).find((x) => x.id === selected);
  if (!o) { fit('angle'); return; }
  const unit = unitOf(current);
  const c = new THREE.Vector3(...o.center);
  const half = new THREE.Vector3(...o.size).multiplyScalar(0.5).addScalar(0.4 * unit);
  stage.fitTo(new THREE.Box3(c.clone().sub(half), c.clone().add(half)), 'angle');
}

window.addEventListener('popstate', () => {
  const id = new URLSearchParams(location.search).get('scan');
  if (id) open(id);
});

(async () => {
  const scans = await loadList();
  const id = new URLSearchParams(location.search).get('scan') || (scans.find((s) => s.final) || scans[0])?.id;
  if (id) open(id);
})();

// handle for automated tests and the browser console
window.__worldcraft = { stage, get arranger() { return arranger; }, get scene() { return current; } };
