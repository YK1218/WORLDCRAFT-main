import { createStage, loadPoints, loadMesh, coverageOverlay, cameraPath, targetMarker, objectBoxes, blockoutScene, cutAway, cutHeight, disposeTree, boxOf } from './scene3d.js';
import { makePlan, Sweep, drawStrip, fmtTime, wrap180 } from './sweep.js';

const $ = (id) => document.getElementById(id);
const els = {
  engineDot: $('engineDot'), engineText: $('engineText'), mockNotice: $('mockNotice'),
  video: $('video'), guide: $('guide'), guideGlyph: $('guideGlyph'), guideArrow: $('guideArrow'),
  guideText: $('guideText'), guideSub: $('guideSub'), guideTilt: $('guideTilt'),
  stats: $('stats'), statLabel: $('statLabel'), statPercent: $('statPercent'), statFrames: $('statFrames'), flash: $('flash'),
  mapBox: $('mapBox'), minimap: $('minimap'), controls: $('controls'), pauseBtn: $('pauseBtn'), buildBtn: $('buildBtn'),
  openBtn: $('openBtn'), sweepBox: $('sweepBox'), sweepStrip: $('sweepStrip'), reticle: $('reticle'),
  targetDot: $('targetDot'), targetGlyph: $('targetGlyph'),
  startCard: $('startCard'), startBtn: $('startBtn'), startError: $('startError'), hostName: $('hostName'),
  quickOpts: $('quickOpts'), fullOpts: $('fullOpts'), quickSteps: $('quickSteps'),
  photoOpts: $('photoOpts'), photoInput: $('photoInput'), photoCount: $('photoCount'), photoProgress: $('photoProgress'),
  preview: $('preview3d'), previewMsg: $('previewMsg'), result: $('result'), resultText: $('resultText'),
  objStrip: $('objStrip'), sheetLink: $('sheetLink'),
  viewerLink: $('viewerLink'), resumeBtn: $('resumeBtn'), meter: $('meter'), percentBig: $('percentBig'),
  kvGood: $('kvGood'), kvWeak: $('kvWeak'), kvFront: $('kvFront'), kvFrames: $('kvFrames'),
  kvRoom: $('kvRoom'), kvUpdate: $('kvUpdate'), log: $('log'),
};

const FRAME_INTERVAL_MS = 350;   // walk-around: frames offered to the server's keyframe picker
const SEND_WIDTH = 960;
const QUICK_MAX_SIDE = 1280;     // quick scan: full photos, they are also what the object crops come from

const state = {
  scanId: null, ws: null, scanning: false, building: false, inflight: false, begun: false, isNew: true,
  mode: 'quick', spot: 'middle',
  keyframes: 0, engine: null, lastUpdate: 0, cov: null, cams: [], room: null, metric: true,
  fitted: false, sameViewSince: 0, closing: false, status: 'ok', done: false,
  objects: [],
};

// quick scan bookkeeping
const quick = {
  sweep: null, shots: new Map(), nextShot: 1, inflight: 0, lastShot: 0, waitStart: 0,
  timerMode: false, autoBuilt: false, offset: null, spotXZ: null, shotFlash: 0, ringNotified: 0, lastSensorT: -1,
};

// Phone compass: live heading/tilt of the back camera.
const sensor = { ok: false, heading: null, pitch: null, t: 0, sentHeading: null, byKf: new Map() };

const stage = createStage(els.preview);
const layers = { points: null, mesh: null, coverage: null, cams: null, target: null, objects: null };
const cap = document.createElement('canvas');
const capCtx = cap.getContext('2d');
els.hostName.textContent = location.host;

// ---------------------------------------------------------------- start card: scan type

function loadPrefs() {
  try {
    const p = JSON.parse(localStorage.getItem('wc-capture') || '{}');
    if (['full', 'quick', 'photos'].includes(p.mode)) state.mode = p.mode;
    if (p.spot === 'corner' || p.spot === 'middle') state.spot = p.spot;
  } catch { /* private window: defaults */ }
}
function savePrefs() {
  try { localStorage.setItem('wc-capture', JSON.stringify({ mode: state.mode, spot: state.spot })); } catch { /* ignore */ }
}

const STEPS = {
  middle: [
    'Stand in the middle of the room. Hold the phone upright at chest height, arm a little out.',
    'Turn slowly on the spot and keep the orange dot in the circle. A photo is taken each time it lines up.',
    'Ring 1 is with the phone tilted a little down, ring 2 tilted a little up. The model builds itself when both are done.',
  ],
  corner: [
    'Stand in a corner and face the middle of the room. Hold the phone upright at chest height.',
    'Turn slowly from one wall to the other, keeping the orange dot in the circle.',
    'Do it twice: tilted a little down, then a little up. The model builds itself when both rings are done.',
  ],
};

function renderStartCard() {
  document.querySelectorAll('[data-mode]').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.mode === state.mode)));
  document.querySelectorAll('[data-spot]').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.spot === state.spot)));
  els.quickOpts.hidden = state.mode !== 'quick';
  els.fullOpts.hidden = state.mode !== 'full';
  els.photoOpts.hidden = state.mode !== 'photos';
  els.quickSteps.innerHTML = STEPS[state.spot].map((t) => `<li>${t}</li>`).join('');
  const n = els.photoInput.files.length;
  els.photoCount.textContent = n ? `${n} photo${n === 1 ? '' : 's'} chosen` : 'Choose photos…';
  els.startBtn.textContent = state.mode === 'quick' ? 'Start quick scan' : state.mode === 'photos'
    ? (n ? `Build from ${n} photos` : 'Build from photos') : 'Start camera';
  els.startBtn.disabled = state.mode === 'photos' && n < 3;
}
document.querySelectorAll('[data-mode]').forEach((b) => b.addEventListener('click', () => {
  state.mode = b.dataset.mode; savePrefs(); renderStartCard();
}));
document.querySelectorAll('[data-spot]').forEach((b) => b.addEventListener('click', () => {
  state.spot = b.dataset.spot; savePrefs(); renderStartCard();
}));
loadPrefs();
renderStartCard();

// ---------------------------------------------------------------- backend status

async function pollHealth() {
  try {
    const h = await (await fetch('/api/health')).json();
    state.engine = h;
    if (h.status === 'ready') {
      els.engineDot.dataset.state = 'ready';
      const model = (h.model || '').split('/').pop();
      els.engineText.textContent = h.engine === 'mock'
        ? 'Simulated room · no GPU'
        : `${model} · ${h.device} · ${h.metric ? 'meters' : 'relative scale'}`;
      els.mockNotice.hidden = h.engine !== 'mock';
      return;
    }
    if (h.status === 'error') {
      els.engineDot.dataset.state = 'error';
      els.engineText.textContent = `Model failed to load: ${h.error}`;
      return;
    }
    els.engineDot.dataset.state = 'loading';
    els.engineText.textContent = `Loading ${(h.model || 'model').split('/').pop()} (first run downloads the weights)…`;
  } catch {
    els.engineDot.dataset.state = 'error';
    els.engineText.textContent = 'Backend not reachable. Is the Python server running?';
  }
  setTimeout(pollHealth, 2000);
}
pollHealth();

// ---------------------------------------------------------------- log & flash

function log(html) {
  const li = document.createElement('li');
  const t = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  li.innerHTML = `${t} ${html}`;
  els.log.prepend(li);
  while (els.log.children.length > 30) els.log.lastChild.remove();
}

let flashTimer = 0;
function flash(text, kind = 'ok', ms = 1400) {
  els.flash.textContent = text;
  els.flash.dataset.kind = kind;
  els.flash.hidden = false;
  clearTimeout(flashTimer);
  flashTimer = setTimeout(() => { els.flash.hidden = true; }, ms);
}

const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------------------------------------------------------------- orientation sensor

// Direction the back camera points, from the phone's orientation (W3C deviceorientation, Z-X'-Y'').
function cameraHeading(alpha, beta, gamma) {
  const r = Math.PI / 180;
  const ca = Math.cos(alpha * r), sa = Math.sin(alpha * r);
  const cb = Math.cos(beta * r), sb = Math.sin(beta * r);
  const cg = Math.cos(gamma * r), sg = Math.sin(gamma * r);
  const dx = -(ca * sg + sa * sb * cg);
  const dy = -(sa * sg - ca * sb * cg);
  const dz = -(cb * cg);
  return {
    heading: ((Math.atan2(dx, dy) * 180) / Math.PI + 360) % 360,  // clockwise, like the map
    pitch: (Math.asin(Math.max(-1, Math.min(1, dz))) * 180) / Math.PI,
  };
}

function onOrientation(e) {
  if (e.alpha == null || e.beta == null || e.gamma == null) return;
  const { heading, pitch } = cameraHeading(e.alpha, e.beta, e.gamma);
  if (sensor.heading == null) {
    sensor.heading = heading;
    sensor.pitch = pitch;
  } else {
    sensor.heading = (sensor.heading + 0.35 * wrap180(heading - sensor.heading) + 360) % 360;
    sensor.pitch += 0.35 * (pitch - sensor.pitch);
  }
  sensor.t = e.timeStamp || performance.now();   // when the reading was made, for turn speed
  sensor.ok = true;
}

async function startSensors() {
  try {
    if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
      const r = await DeviceOrientationEvent.requestPermission(); // iPhone: must be from a tap
      if (r !== 'granted') return;
    }
    window.addEventListener('deviceorientation', onOrientation);
  } catch { /* no compass: walk-around guidance updates with each map; quick scan uses a timer */ }
}

// Walk-around: room-frame heading = the map's heading at the last keyframe + how far the phone turned since.
function liveYaw() {
  const cur = state.cov && state.cov.current;
  if (!cur) return null;
  const at = sensor.byKf.get(cur.kf);
  if (sensor.ok && sensor.heading != null && at != null) {
    return (cur.yaw + wrap180(sensor.heading - at) + 360) % 360;
  }
  return cur.yaw;
}

function livePitch() {
  if (sensor.ok && sensor.pitch != null) return sensor.pitch;
  return state.cov && state.cov.current ? state.cov.current.pitch : null;
}

// ---------------------------------------------------------------- start / camera

els.startBtn.addEventListener('click', () => (state.mode === 'photos' ? buildFromPhotos() : start()));
els.photoInput.addEventListener('change', renderStartCard);

// Photos: upload them one by one, then build (same pipeline: one pass, masking, objects, shapes).
async function buildFromPhotos() {
  const files = [...els.photoInput.files];
  if (files.length < 3) return;
  els.startError.hidden = true;
  els.startBtn.disabled = true;
  const say = (t) => { els.photoProgress.hidden = false; els.photoProgress.textContent = t; };
  try {
    const res = await fetch('/api/scans?mode=photos', { method: 'POST' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const { id } = await res.json();
    for (let i = 0; i < files.length; i++) {
      say(`Uploading photo ${i + 1} of ${files.length}…`);
      const r = await fetch(`/api/scans/${id}/photos`, { method: 'POST', body: files[i], headers: { 'Content-Type': files[i].type || 'image/jpeg' } });
      if (!r.ok) throw new Error(`${files[i].name}: ${(await r.json()).detail || r.status}`);
    }
    say(`Building the room from ${files.length} photos… (one pass, people and windows masked; up to a minute)`);
    const b = await fetch(`/api/scans/${id}/build`, { method: 'POST' });
    const out = await b.json();
    if (!b.ok) throw new Error(out.detail || b.status);
    const r = out.room || {};
    say(`Done: ${r.width} × ${r.depth} × ${r.height} m, ${(out.objects || []).length} objects, in ${out.seconds}s. Opening the model…`);
    location.href = out.viewer_url;
  } catch (err) {
    showStartError(`Could not build from photos: ${err.message}`);
    els.startBtn.disabled = false;
  }
}

async function start() {
  els.startError.hidden = true;
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    showStartError('The camera only works on https:// or on localhost. On a phone, start the server with "python run.py --https" and open the https:// address it prints.');
    return;
  }
  startSensors();
  const resumeId = new URLSearchParams(location.search).get('scan');
  try {
    // Quick scan: 4:3 photos see more per shot (wider when the phone is upright).
    const video = state.mode === 'quick' && !resumeId
      ? { facingMode: { ideal: 'environment' }, width: { ideal: 1440 }, height: { ideal: 1080 }, aspectRatio: { ideal: 4 / 3 } }
      : { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } };
    const stream = await navigator.mediaDevices.getUserMedia({ audio: false, video });
    els.video.srcObject = stream;
    await els.video.play().catch(() => {});
  } catch (err) {
    const msg = err.name === 'NotAllowedError' ? 'Camera access was blocked. Allow it in the address bar and try again.'
      : err.name === 'NotFoundError' ? 'No camera found.'
      : err.name === 'NotReadableError' ? 'The camera is busy in another app.'
      : `Camera error: ${err.message}`;
    showStartError(msg);
    return;
  }

  try {
    if (resumeId) {
      state.scanId = resumeId;
      state.isNew = false;
    } else {
      const res = await fetch('/api/scans', { method: 'POST' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.scanId = (await res.json()).id;
      history.replaceState(null, '', `/?scan=${state.scanId}`);
    }
  } catch (err) {
    showStartError(`Could not start a scan on the backend: ${err.message}`);
    return;
  }

  connect();
  // Phones: the camera view fills the screen, with the map in the bottom-right corner.
  if (window.matchMedia('(max-width: 860px)').matches) {
    document.querySelector('.cam-pane').scrollIntoView({ block: 'start', behavior: 'smooth' });
  }
  els.startCard.hidden = true;
  els.controls.hidden = false;
  els.stats.hidden = false;
  els.mapBox.hidden = false;
  state.scanning = true;
  setGuideStatic('Connecting…', '', 'scan');
  requestAnimationFrame(frameLoop);
  setInterval(tickAge, 1000);
}

function showStartError(text) {
  els.startError.textContent = text;
  els.startError.hidden = false;
}

// Called once the server has said hello (so a resumed scan keeps its own mode).
function beginCapture(hello) {
  state.begun = true;
  if (!state.isNew && hello.mode) {
    state.mode = hello.mode;
    state.spot = hello.spot || 'middle';
  }
  if (state.isNew) state.ws.send(JSON.stringify({ type: 'start', mode: state.mode, spot: state.spot }));
  log(`Scan <b>${state.scanId}</b> started (${state.mode === 'quick' ? `quick, ${state.spot}` : 'walk-around'})`);
  if (state.mode === 'quick') {
    startSweep();
  } else {
    setGuideStatic('Move slowly. The first map appears after a few keyframes.', '', 'scan');
    setInterval(sendFrame, FRAME_INTERVAL_MS);
  }
  syncButtons();
}

function startSweep() {
  quick.sweep = new Sweep(makePlan(state.spot));
  quick.waitStart = performance.now();
  quick.autoBuilt = false;
  quick.ringNotified = 0;
  els.sweepBox.hidden = false;
  els.reticle.hidden = false;
  els.statLabel.textContent = 'Quick scan';
  setGuideStatic(state.spot === 'corner' ? 'Face the middle of the room…' : 'Hold the phone upright…', 'waiting for the motion sensor', 'scan');
}

// ---------------------------------------------------------------- websocket

function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws/scans/${state.scanId}`);
  ws.binaryType = 'arraybuffer';
  state.ws = ws;
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = () => {
    state.inflight = false;
    // photos in flight are lost with the connection: free their slots again
    for (const s of quick.shots.values()) quick.sweep?.mark(s.ring, s.bin, 0, performance.now());
    quick.shots.clear();
    quick.inflight = 0;
    if (state.closing) return;
    log('Connection lost, reconnecting…');
    setTimeout(connect, 2000);
  };
}

// Walk-around: offer a frame; the server keeps it if it is sharp and shows something new.
async function sendFrame() {
  const ws = state.ws;
  if (!state.scanning || state.building || !ws || ws.readyState !== 1 || state.inflight || ws.bufferedAmount > 2e6) return;
  const v = els.video;
  if (!v.videoWidth) return;
  state.inflight = true; // held until the server answers with a 'frame' message
  const w = Math.min(SEND_WIDTH, v.videoWidth);
  const h = Math.round((w * v.videoHeight) / v.videoWidth);
  if (cap.width !== w) { cap.width = w; cap.height = h; }
  capCtx.drawImage(v, 0, 0, w, h);
  sensor.sentHeading = sensor.ok ? sensor.heading : null;
  const blob = await new Promise((r) => cap.toBlob(r, 'image/jpeg', 0.85));
  if (!blob || ws.readyState !== 1) { state.inflight = false; return; }
  ws.send(await blob.arrayBuffer());
}

// Quick scan: take one photo for a sweep direction (the phone decided it's lined up and steady).
async function shoot(ring, bin, yaw, pitch) {
  const ws = state.ws;
  const v = els.video;
  if (!ws || ws.readyState !== 1 || !v.videoWidth) return;
  const now = performance.now();
  quick.sweep.mark(ring, bin, 1, now);
  quick.inflight++;
  quick.lastShot = now;
  quick.shotFlash = now;
  const id = quick.nextShot++;
  quick.shots.set(id, { ring, bin });
  const scale = Math.min(1, QUICK_MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
  const w = Math.round(v.videoWidth * scale), h = Math.round(v.videoHeight * scale);
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  c.getContext('2d').drawImage(v, 0, 0, w, h);
  const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', 0.9));
  const buf = blob ? await blob.arrayBuffer() : null;
  if (!buf || ws.readyState !== 1) {
    quick.shots.delete(id);
    quick.inflight = Math.max(0, quick.inflight - 1);
    quick.sweep.mark(ring, bin, 0, performance.now());
    return;
  }
  const r1 = (x) => (x == null ? null : Math.round(x * 10) / 10);
  // meta and photo back to back, so they always arrive as a pair
  ws.send(JSON.stringify({ type: 'shot', shot: id, yaw: r1(yaw), pitch: r1(pitch), ring, bin }));
  ws.send(buf);
}

function onMessage(msg) {
  switch (msg.type) {
    case 'hello':
      state.keyframes = msg.keyframes;
      updateFrames();
      if (!state.begun) beginCapture(msg);
      if (msg.state === 'done') log('This scan already has a model. Press <b>Keep scanning</b> to add more.');
      break;
    case 'frame':
      state.keyframes = msg.keyframes;
      updateFrames();
      if (msg.shot != null) { onShotResult(msg); break; }
      state.inflight = false;
      if (msg.accepted) {
        if (sensor.sentHeading != null) sensor.byKf.set(msg.keyframes - 1, sensor.sentHeading);
        state.sameViewSince = 0;
        flash(`Keyframe ${msg.keyframes}`, 'ok');
      } else if (msg.reason === 'blurry') {
        flash('Blurry: move slower', 'skip');
      } else if (msg.reason === 'full') {
        flash('Keyframe limit reached. Press Build 3D model.', 'skip', 3000);
      } else if (msg.reason === 'same view') {
        state.sameViewSince ||= performance.now();
        if (performance.now() - state.sameViewSince > 5000) flash('Already covered: follow the arrow', 'skip');
      }
      break;
    case 'recon_start':
      els.kvUpdate.textContent = msg.kind === 'final' ? 'building final model…' : 'updating…';
      if (msg.kind === 'final') log(`Building the final model from all <b>${msg.keyframes}</b> photos…`);
      break;
    case 'recon_done':
      onRecon(msg);
      break;
    case 'error':
      log(`<b>Error:</b> ${escapeHtml(msg.message)}`);
      flash(msg.message, 'skip', 4000);
      if (state.building) {
        state.building = false;
        state.scanning = true;
        quick.autoBuilt = false;
        syncButtons();
      }
      break;
  }
}

function onShotResult(msg) {
  const s = quick.shots.get(msg.shot);
  quick.shots.delete(msg.shot);
  quick.inflight = Math.max(0, quick.inflight - 1);
  if (!s || !quick.sweep) return;
  const now = performance.now();
  if (msg.accepted) {
    quick.sweep.mark(s.ring, s.bin, 2, now);
    const { done, total } = quick.sweep.counts();
    flash(`Photo ${done} of ${total}`, 'ok', 900);
  } else {
    quick.sweep.mark(s.ring, s.bin, 0, now);
    flash(msg.reason === 'blurry' ? 'Blurry, hold steadier: retaking' : `Photo skipped (${msg.reason})`, 'skip');
  }
}

// ---------------------------------------------------------------- 3D + coverage updates

async function onRecon(msg) {
  const final = msg.kind === 'final';
  state.lastUpdate = Date.now();
  state.cov = msg.coverage || null;
  state.cams = msg.cameras || [];
  state.room = msg.room;
  state.metric = !!msg.metric;
  state.status = msg.status || 'ok';
  if (msg.heading_offset != null) quick.offset = msg.heading_offset;
  if (msg.spot_xz) quick.spotXZ = msg.spot_xz;
  const chunk = msg.chunk || {};
  if (!final) {
    log(chunk.status === 'lost'
      ? '<b>Tracking lost</b>: those frames did not fit the map'
      : `Map: ${msg.frames_in_map} frames${state.mode === 'quick' ? '' : `, ${state.cov ? state.cov.percent : 0}% scanned`}${chunk.seconds ? `, ${chunk.seconds}s` : ''}`);
  } else {
    log(`Final model: ${msg.frames_in_map} photos (${msg.method || 'stitched'}) in ${msg.seconds}s, ${(msg.objects || []).length} objects`);
  }

  const unit = state.metric ? 1 : roomUnit(msg.room);
  try {
    replaceLayer('points', await loadPoints(msg.ply_url, unit * 0.012));
  } catch (err) {
    log(`<b>Could not load the preview:</b> ${escapeHtml(err.message || err)}`);
  }
  if (final && msg.blockout) {
    // the finished room as simple shapes: floor, wall slabs, one block (or table / seat) per object
    replaceLayer('mesh', blockoutScene(msg.blockout, msg.objects));
    if (layers.points) layers.points.visible = false;
  } else if (final && msg.mesh_url) {
    try {
      replaceLayer('mesh', await loadMesh(msg.mesh_url));
      if (layers.points) layers.points.visible = false;
    } catch (err) {
      log(`<b>Could not load the mesh:</b> ${escapeHtml(err.message || err)}`);
    }
  }
  replaceLayer('coverage', coverageOverlay(state.cov));
  if (layers.coverage) layers.coverage.visible = !final && state.mode !== 'quick';
  replaceLayer('cams', cameraPath(state.cams, unit * 0.15));
  const g = state.cov && state.cov.guidance;
  const cur = state.cov && state.cov.current;
  replaceLayer('target', g && g.target && cur && !final && state.mode !== 'quick' ? targetMarker([cur.x, cur.y, cur.z], g.target, unit) : null);
  replaceLayer('objects', final && !msg.blockout ? objectBoxes(msg.objects, unit) : null);
  if (final) {
    // dollhouse view, so the furniture and its boxes aren't hidden under the ceiling
    const y = cutHeight(msg.room, unit);
    cutAway(layers.mesh, y);
    cutAway(layers.points, y);
  }
  stage.scaleGrid(unit);
  els.previewMsg.hidden = true;
  if ((!state.fitted || final) && layers.points) {
    stage.fitTo(boxOf(layers.points));
    state.fitted = true;
  }

  updateCoverage();
  if (final) showResult(msg);
}

function showResult(msg) {
  state.building = false;
  state.scanning = false;
  state.done = true;
  state.objects = msg.objects || [];
  const r = msg.room;
  const dims = `${r.width} × ${r.depth} × ${r.height} ${r.units === 'm' ? 'm' : '(relative units)'}`;
  const n = state.objects.length;
  const took = state.mode === 'quick' && quick.sweep ? ` Sweep ${fmtTime(quick.sweep.elapsed(performance.now()))}, build ${msg.seconds}s.` : '';
  els.resultText.textContent = `Model ready: ${dims}, ${n} object${n === 1 ? '' : 's'} boxed, from ${msg.frames_in_map} photos.${took}`;
  els.viewerLink.href = msg.viewer_url;
  els.openBtn.href = msg.viewer_url;
  els.objStrip.innerHTML = state.objects.map((o) => {
    const num = parseInt(o.id.split('_')[1], 10);
    const pic = o.cutout || o.crop;
    const img = pic ? `<img src="/scans/${encodeURIComponent(state.scanId)}/${pic}?v=${Date.now()}" alt="Object ${num}" loading="lazy">` : '<span class="ph"></span>';
    const size = o.size.map((v) => v.toFixed(2)).join(' × ');
    return `<figure class="obj-card" title="${escapeHtml(o.shape_hint)}">${img}<b>${num}</b><figcaption>${escapeHtml(shortHint(o.shape_hint))}<small>${size}${state.metric ? ' m' : ''}</small></figcaption></figure>`;
  }).join('');
  els.objStrip.hidden = !n;
  els.sheetLink.hidden = !msg.sheet_url;
  if (msg.sheet_url) els.sheetLink.href = msg.sheet_url;
  els.result.hidden = false;
  els.sweepBox.hidden = true;
  els.reticle.hidden = true;
  els.targetDot.hidden = true;
  setGuideStatic(`Room ready: ${n} object${n === 1 ? '' : 's'} found`, 'boxes are on the map · open the model for the 3D view', 'done');
  syncButtons();
}

const shortHint = (h) => (h || 'object').split(' (')[0];

function roomUnit(room) {
  if (!room) return 1;
  const d = Math.hypot(room.width, room.depth, room.height);
  return d > 0 ? d / 6 : 1;
}

function replaceLayer(name, obj) {
  if (layers[name]) {
    stage.scene.remove(layers[name]);
    disposeTree(layers[name]);
  }
  layers[name] = obj;
  if (obj) stage.scene.add(obj);
}

function updateFrames() {
  if (state.mode !== 'quick') els.statFrames.textContent = `${state.keyframes} keyframe${state.keyframes === 1 ? '' : 's'}`;
  syncButtons();
}

function syncButtons() {
  const quickMode = state.mode === 'quick';
  els.buildBtn.hidden = state.done;
  els.openBtn.hidden = !state.done;
  els.buildBtn.disabled = state.building || state.keyframes < (quickMode ? 6 : 3);
  els.buildBtn.textContent = state.building ? 'Building…' : quickMode ? 'Build now' : 'Build 3D model';
  els.pauseBtn.textContent = state.done ? 'Keep scanning' : state.scanning ? 'Pause' : 'Resume';
  els.pauseBtn.disabled = state.building;
}

function updateCoverage() {
  const cov = state.cov;
  if (!cov) return;
  els.meter.style.width = `${cov.percent}%`;
  els.percentBig.textContent = `${cov.percent}%`;
  if (state.mode !== 'quick') els.statPercent.textContent = `${cov.percent}%`;
  const u = state.metric ? 'm²' : 'cells';
  const area = (n) => (state.metric && cov.voxels ? `${(n * cov.voxels.size * cov.voxels.size).toFixed(1)} ${u}` : `${n} ${u}`);
  els.kvGood.textContent = area(cov.surface_good || 0);
  els.kvWeak.textContent = state.mode === 'quick' ? 'n/a (one spot)' : area(cov.surface_weak || 0);
  els.kvFront.textContent = `${cov.frontier || 0} spots`;
  const m = state.cams.length;
  els.kvFrames.textContent = `${m} in map of ${state.keyframes}`;
  const r = state.room;
  if (r) els.kvRoom.textContent = `${r.width} × ${r.depth} × ${r.height}${r.units === 'm' ? ' m' : ' rel.'}`;
  tickAge();
}

function tickAge() {
  if (!state.lastUpdate) return;
  const s = Math.round((Date.now() - state.lastUpdate) / 1000);
  const t = s < 2 ? 'just now' : `${s}s ago`;
  if (!els.kvUpdate.textContent.includes('…')) els.kvUpdate.textContent = t;
}

// ---------------------------------------------------------------- guidance

function setGuideStatic(text, sub, mode) {
  els.guide.hidden = false;
  els.guide.dataset.done = String(mode === 'done');
  els.guide.dataset.mode = mode;
  els.guideText.textContent = text;
  els.guideSub.textContent = sub;
  els.guideGlyph.textContent = mode === 'done' ? '✓' : mode === 'lost' ? '!' : '•';
  els.guideArrow.style.transform = 'none';
  els.guideTilt.hidden = true;
}

function setGuide(text, sub, glyph, rotate = 0, mode = 'look') {
  els.guide.hidden = false;
  els.guide.dataset.done = String(mode === 'done');
  els.guide.dataset.mode = mode;
  els.guideText.textContent = text;
  els.guideSub.textContent = sub;
  els.guideGlyph.textContent = glyph;
  els.guideArrow.style.transform = rotate ? `rotate(${rotate}deg)` : 'none';
  els.guideTilt.hidden = true;
}

// Walk-around: Next-Best-View from the backend, turned live with the compass.
function updateGuide() {
  const cov = state.cov;
  const g = cov && cov.guidance;
  if (!g || state.building || (!state.scanning && !els.result.hidden)) return;
  const age = state.lastUpdate ? Math.round((Date.now() - state.lastUpdate) / 1000) : 0;
  const sub = `${sensor.ok ? 'live heading' : 'map'} · updated ${age < 2 ? 'just now' : `${age}s ago`}`;
  if (g.action === 'done') { setGuideStatic(g.text, sub, 'done'); return; }
  if (g.action === 'relocate') { setGuideStatic(g.text, sub, 'lost'); return; }
  if (g.target_yaw == null) { setGuideStatic(g.text, sub, 'scan'); return; }

  const yaw = liveYaw();
  const turn = yaw == null ? g.turn_deg : wrap180(g.target_yaw - yaw);
  let head;
  if (Math.abs(turn) < 15) head = g.action === 'move' ? 'Walk forward' : 'Hold here';
  else if (Math.abs(turn) > 150) head = 'Turn around';
  else head = `Turn ${turn > 0 ? 'right' : 'left'} ${Math.round(Math.abs(turn) / 5) * 5}°`;

  let tilt = '';
  const pitch = livePitch();
  if (g.action === 'look' && pitch != null && g.target_pitch != null) {
    const dp = g.target_pitch - pitch;
    if (dp < -12) tilt = '↓ tilt down';
    else if (dp > 12) tilt = '↑ tilt up';
  }
  const what = g.action === 'move' ? 'toward the orange ring on the map' : (g.reason || 'not scanned yet');
  setGuide(`${head}: ${what}`, (g.text.startsWith('Too fast') ? 'Too fast, frames are blurry · ' : '') + sub,
    Math.abs(turn) < 15 && !tilt ? '●' : '↑', Math.abs(turn) < 15 ? 0 : turn);
  els.guideTilt.hidden = !tilt;
  els.guideTilt.textContent = tilt;
}

// Quick scan: decide when to shoot, and steer with the dot + arrow.
function quickTick(now) {
  const sw = quick.sweep;
  if (!sw || !state.scanning || state.building || state.done) return;
  if (!sw.started) {
    if (sensor.ok && sensor.heading != null) {
      sw.start(sensor.heading, now);
    } else if (now - quick.waitStart > 2500) {
      quick.timerMode = true;
      sw.start(0, now);
      log('No motion sensor: photos are taken on a timer. Turn slowly and evenly.');
    } else {
      return;
    }
  }
  if (quick.timerMode) {
    if (now - quick.lastShot > 900 && quick.inflight < 2) {
      for (let r = 0; r < sw.status.length; r++) {
        const b = sw.status[r].indexOf(0);
        if (b >= 0) { shoot(r, b, null, null); break; }
      }
    }
  } else {
    if (sensor.t !== quick.lastSensorT) {
      quick.lastSensorT = sensor.t;
      sw.update(sensor.heading, sensor.pitch, sensor.t);
    }
    const s = sw.shot();
    if (s && quick.inflight < 3 && now - quick.lastShot > 250) shoot(s.ring, s.bin, sw.yaw, sw.pitch);
  }
  if (sw.complete() && !quick.autoBuilt && quick.inflight === 0) {
    quick.autoBuilt = true;
    setTimeout(build, 300);
  }
}

// Field of view on screen (the video is cropped to fill the screen). Phones' main cameras see
// about 65° across the long side of the photo.
function screenFov() {
  const v = els.video;
  const W = els.video.clientWidth, H = els.video.clientHeight;
  const vw = v.videoWidth || 3, vh = v.videoHeight || 4;
  const t = Math.tan((65 / 2) * Math.PI / 180);
  const fovW = 2 * Math.atan(t * (vw >= vh ? 1 : vw / vh)) * 180 / Math.PI;
  const fovH = 2 * Math.atan(t * (vh >= vw ? 1 : vh / vw)) * 180 / Math.PI;
  const s = Math.max(W / vw, H / vh);
  return { W, H, degX: fovW * (W / (vw * s)), degY: fovH * (H / (vh * s)) };
}

function updateQuickGuide(now) {
  const sw = quick.sweep;
  if (!sw || !sw.started) return;
  const { done, total } = sw.counts();
  const r = sw.ringIndex();
  const t = fmtTime(sw.elapsed(now));
  els.statPercent.textContent = t;
  els.statFrames.textContent = `${done} of ${total} photos`;
  if (state.done) return;
  if (state.building) { setGuideStatic('Building the room and boxing every object…', 'one pass over all photos', 'scan'); hideTarget(); return; }
  if (sw.complete()) { setGuideStatic(`Sweep done in ${t}`, 'building the room…', 'done'); hideTarget(); return; }
  if (!state.scanning) { setGuideStatic('Paused', `${done} of ${total} photos`, 'scan'); hideTarget(); return; }
  const ringTxt = `ring ${r + 1} of 2 · ${sw.plan.rings[r].label}`;
  const sub = `${ringTxt} · ${done}/${total} photos · ${t}`;

  if (quick.timerMode) {
    setGuide(`Turn slowly on the spot, phone ${sw.plan.rings[r].label}`, `no motion sensor: a photo every second · ${sub}`, '↻');
    hideTarget();
    return;
  }

  if (r === 1 && quick.ringNotified === 0) {
    quick.ringNotified = 1;
    flash('Ring 1 done ✓ Now tilt up and turn again', 'ok', 2600);
  }

  const tg = sw.target();
  if (!tg) return;
  const plan = sw.plan;
  const yawOk = Math.abs(tg.dYaw) <= plan.window;
  const pitchOk = Math.abs(tg.dPitch) <= plan.pitchTol;
  if (sw.tooFast) setGuide('Slow down', sub, '!', 0, 'lost');
  else if (!yawOk) setGuide(tg.missed ? `Back ${tg.dYaw > 0 ? 'right' : 'left'} a little: one photo was missed` : `Turn ${tg.dYaw > 0 ? 'right' : 'left'} slowly`, sub, '↑', tg.dYaw > 0 ? 90 : -90);
  else if (!pitchOk) setGuide(tg.dPitch < 0 ? 'Tilt down a little' : 'Tilt up a little', sub, tg.dPitch < 0 ? '↓' : '↑');
  else setGuide('Hold steady', sub, '●');

  // reticle + target dot on the camera view
  const fov = screenFov();
  const pxX = fov.W / fov.degX, pxY = fov.H / fov.degY;
  let x = fov.W / 2 + tg.dYaw * pxX;
  let y = fov.H / 2 - tg.dPitch * pxY;
  const m = 34;
  const cx = Math.max(m, Math.min(fov.W - m, x));
  const cy = Math.max(m + 110, Math.min(fov.H - m - 60, y));
  const edge = cx !== x || cy !== y;
  els.targetDot.hidden = false;
  els.targetDot.style.transform = `translate(${cx}px, ${cy}px)`;
  els.targetDot.dataset.edge = String(edge);
  if (edge) {
    const ang = Math.atan2(y - fov.H / 2, x - fov.W / 2) * 180 / Math.PI;
    els.targetGlyph.textContent = '➜';
    els.targetGlyph.style.transform = `rotate(${ang}deg)`;
  } else {
    els.targetGlyph.textContent = '';
    els.targetGlyph.style.transform = 'none';
  }
  els.reticle.dataset.state = now - quick.shotFlash < 220 ? 'shot' : yawOk && pitchOk ? 'aligned' : '';
}

function hideTarget() {
  els.targetDot.hidden = true;
  els.reticle.dataset.state = '';
}

// ---------------------------------------------------------------- minimaps (fixed orientation)

const MAP_COLORS = {
  1: [79, 209, 197, 0.28],   // floor / open space seen
  2: [79, 209, 197, 0.9],    // wall or furniture seen well
  3: [255, 138, 61, 0.75],   // not scanned yet (quick scan: hidden from where you stand)
  4: [242, 193, 78, 0.85],   // seen from one angle only
  5: [255, 138, 61, 0.26],   // floor seen, ceiling above not yet
};
const rgba = (c) => `rgba(${c[0]}, ${c[1]}, ${c[2]}, ${c[3]})`;
let mapCache = { key: '', bytes: null, img: null };

function mapBytes(f) {
  if (mapCache.key !== f.data) {
    const bytes = Uint8Array.from(atob(f.data), (ch) => ch.charCodeAt(0));
    const img = document.createElement('canvas');
    img.width = f.cols; img.height = f.rows;
    const ictx = img.getContext('2d');
    const id = ictx.createImageData(f.cols, f.rows);
    for (let i = 0; i < bytes.length; i++) {
      const c = MAP_COLORS[bytes[i]];
      if (!c) continue;
      id.data[i * 4] = c[0]; id.data[i * 4 + 1] = c[1]; id.data[i * 4 + 2] = c[2]; id.data[i * 4 + 3] = Math.round(c[3] * 255);
    }
    ictx.putImageData(id, 0, 0);
    mapCache = { key: f.data, bytes, img };
  }
  return mapCache;
}

function mapCanvas() {
  const c = els.minimap;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.round(c.clientWidth * dpr), H = Math.round(c.clientHeight * dpr);
  if (!W || !H) return null;
  if (c.width !== W || c.height !== H) { c.width = W; c.height = H; }
  const ctx = c.getContext('2d');
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = 'rgba(11, 16, 18, 0.65)';
  ctx.fillRect(0, 0, W, H);
  return { ctx, W, H, dpr };
}

function drawScaleBar(ctx, W, H, dpr, pxPerUnit) {
  const pad = 14 * dpr;
  ctx.strokeStyle = 'rgba(229,237,239,0.7)';
  ctx.lineWidth = 1.5 * dpr;
  ctx.beginPath();
  ctx.moveTo(pad, H - pad * 0.7);
  ctx.lineTo(pad + pxPerUnit, H - pad * 0.7);
  ctx.stroke();
  ctx.fillStyle = 'rgba(229,237,239,0.8)';
  ctx.font = `${9 * dpr}px "JetBrains Mono", monospace`;
  ctx.textAlign = 'left';
  ctx.fillText(state.metric ? '1 m' : 'scale', pad, H - pad * 0.7 - 4 * dpr);
}

function drawObjectFootprints(ctx, toPx, dpr) {
  if (!state.objects.length) return;
  ctx.lineWidth = 1.5 * dpr;
  ctx.font = `700 ${10 * dpr}px "JetBrains Mono", monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  state.objects.forEach((o) => {
    const pts = o.footprint.map(([x, z]) => toPx(x, z));
    ctx.strokeStyle = 'rgba(244, 241, 232, 0.95)';
    ctx.fillStyle = 'rgba(244, 241, 232, 0.14)';
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    const [cx, cy] = toPx(o.center[0], o.center[2]);
    ctx.fillStyle = '#FF8A3D';
    ctx.beginPath(); ctx.arc(cx, cy, 7.5 * dpr, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = '#1A0D04';
    ctx.fillText(String(parseInt(o.id.split('_')[1], 10)), cx, cy + 0.5 * dpr);
  });
  ctx.textBaseline = 'alphabetic';
}

// Walk-around map: room frame, up = the start direction squared to the nearest wall.
function drawMinimap() {
  const cv = mapCanvas();
  if (!cv) return;
  const { ctx, W, H, dpr } = cv;
  const cov = state.cov;
  if (!cov || !cov.minimap) {
    ctx.fillStyle = '#8EA0A6';
    ctx.font = `${12 * dpr}px "JetBrains Mono", monospace`;
    ctx.textAlign = 'center';
    ctx.fillText('map appears after', W / 2, H / 2 - 6 * dpr);
    ctx.fillText('a few keyframes', W / 2, H / 2 + 12 * dpr);
    return;
  }
  const f = cov.minimap;
  const { img } = mapBytes(f);
  const pad = 14 * dpr;
  const s = Math.min((W - 2 * pad) / f.cols, (H - 2 * pad) / f.rows);
  const ox = (W - f.cols * s) / 2, oy = (H - f.rows * s) / 2;
  const toPx = (x, z) => [ox + ((x - f.origin[0]) / f.cell) * s, oy + ((z - f.origin[1]) / f.cell) * s];
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, ox, oy, f.cols * s, f.rows * s);
  drawScaleBar(ctx, W, H, dpr, (state.metric ? 1 : roomUnit(state.room)) / f.cell * s);
  drawObjectFootprints(ctx, toPx, dpr);

  const trail = cov.trail || [];
  if (trail.length > 1) {
    ctx.strokeStyle = 'rgba(219,231,234,0.55)';
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    trail.forEach((t, i) => {
      const [x, y] = toPx(t.x, t.z);
      if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
    });
    ctx.stroke();
  }

  const cur = cov.current;
  if (!cur) return;
  const [px, py] = toPx(cur.x, cur.z);
  const g = cov.guidance;
  if (g && g.target && !g.done && !state.done) {
    const [tx, ty] = toPx(g.target[0], g.target[2]);
    ctx.setLineDash([5 * dpr, 4 * dpr]);
    ctx.strokeStyle = '#FF8A3D';
    ctx.lineWidth = 2 * dpr;
    ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(tx, ty); ctx.stroke();
    ctx.setLineDash([]);
    const pulse = 1 + 0.25 * Math.sin(performance.now() / 250);
    ctx.beginPath(); ctx.arc(tx, ty, 6 * dpr * pulse, 0, Math.PI * 2); ctx.stroke();
  }
  viewCone(ctx, px, py, liveYaw(), dpr);
  youDot(ctx, px, py, dpr);
}

function viewCone(ctx, px, py, yaw, dpr, half = 0.45) {
  if (yaw == null) return;
  const a = ((yaw - 90) * Math.PI) / 180;
  const R = 30 * dpr;
  const grad = ctx.createRadialGradient(px, py, 0, px, py, R);
  grad.addColorStop(0, 'rgba(229,237,239,0.5)');
  grad.addColorStop(1, 'rgba(229,237,239,0)');
  ctx.fillStyle = grad;
  ctx.beginPath(); ctx.moveTo(px, py); ctx.arc(px, py, R, a - half, a + half); ctx.closePath(); ctx.fill();
}

function youDot(ctx, px, py, dpr) {
  ctx.fillStyle = '#E5EDEF';
  ctx.strokeStyle = '#0F1518';
  ctx.lineWidth = 2 * dpr;
  ctx.beginPath(); ctx.arc(px, py, 5 * dpr, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
}

// Quick-scan map: up is exactly the direction the phone faced when the sweep started. Shows the
// photo directions done (inner = tilted down, outer = tilted up), where the phone points now,
// the room as soon as the backend has it, and the object boxes at the end.
function drawQuickMap(now) {
  const cv = mapCanvas();
  if (!cv) return;
  const { ctx, W, H, dpr } = cv;
  const sw = quick.sweep;
  const corner = sw ? sw.plan.spot === 'corner' : state.spot === 'corner';
  const f = state.cov && state.cov.minimap;
  const unit = state.metric ? 1 : roomUnit(state.room);
  const off = ((quick.offset ?? 0) * Math.PI) / 180;
  const c = Math.cos(off), s = Math.sin(off);
  const [ux, uz] = quick.spotXZ || [0, 0];
  // room (x, z) -> start-up frame (e right, n up), metres from where you stand
  const rot = (x, z) => [(x - ux) * c + (z - uz) * s, (x - ux) * s - (z - uz) * c];

  // extent: the room if known, otherwise a nominal 2.5 m around you
  let eMin, eMax, nMin, nMax;
  if (f) {
    eMin = nMin = Infinity; eMax = nMax = -Infinity;
    for (const [col, row] of [[0, 0], [f.cols, 0], [0, f.rows], [f.cols, f.rows]]) {
      const [e, n] = rot(f.origin[0] + col * f.cell, f.origin[1] + row * f.cell);
      eMin = Math.min(eMin, e); eMax = Math.max(eMax, e); nMin = Math.min(nMin, n); nMax = Math.max(nMax, n);
    }
  } else if (corner) {
    [eMin, eMax, nMin, nMax] = [-2.2 * unit, 2.2 * unit, -0.6 * unit, 3.4 * unit];
  } else {
    [eMin, eMax, nMin, nMax] = [-2.5 * unit, 2.5 * unit, -2.5 * unit, 2.5 * unit];
  }
  eMin = Math.min(eMin, -0.3 * unit); eMax = Math.max(eMax, 0.3 * unit);
  nMin = Math.min(nMin, -0.3 * unit); nMax = Math.max(nMax, 0.3 * unit);
  const pad = 12 * dpr;
  const k = Math.min((W - 2 * pad) / (eMax - eMin), (H - 2 * pad) / (nMax - nMin));
  const cx = W / 2 - k * (eMin + eMax) / 2;
  const cy = H / 2 + k * (nMin + nMax) / 2;
  const toPx = (x, z) => { const [e, n] = rot(x, z); return [cx + k * e, cy - k * n]; };

  if (f) {
    const { img } = mapBytes(f);
    const kc = k * f.cell;
    const dx = f.origin[0] - ux, dz = f.origin[1] - uz;
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.setTransform(kc * c, -kc * s, kc * s, kc * c, cx + k * (dx * c + dz * s), cy - k * (dx * s - dz * c));
    ctx.drawImage(img, 0, 0);
    ctx.restore();
  }

  // photo directions taken: inner fan = ring 1 (tilted down), outer band = ring 2 (tilted up)
  if (sw && !state.done) {
    const R1 = Math.min(W, H) * 0.24, R2 = Math.min(W, H) * 0.36;
    const half = (sw.plan.step / 2) * Math.PI / 180;
    sw.plan.centers.forEach((center, b) => {
      const a = ((center - 90) * Math.PI) / 180;
      [0, 1].forEach((r) => {
        const st = sw.status[r][b];
        if (!st) return;
        ctx.fillStyle = st === 2 ? `rgba(79, 209, 197, ${r ? 0.32 : 0.42})` : 'rgba(79, 209, 197, 0.18)';
        ctx.beginPath();
        if (r === 0) { ctx.moveTo(cx, cy); ctx.arc(cx, cy, R1, a - half, a + half); }
        else { ctx.arc(cx, cy, R2, a - half, a + half); ctx.arc(cx, cy, R1, a + half, a - half, true); }
        ctx.closePath();
        ctx.fill();
      });
    });
    const tg = sw.target();
    if (tg) {
      const a = ((tg.center - 90) * Math.PI) / 180;
      const R = tg.ring ? R2 : R1;
      const pulse = 0.6 + 0.4 * Math.sin(now / 180);
      ctx.strokeStyle = `rgba(255, 138, 61, ${pulse})`;
      ctx.lineWidth = 3 * dpr;
      ctx.beginPath(); ctx.arc(cx, cy, R, a - half, a + half); ctx.stroke();
    }
  }

  drawScaleBar(ctx, W, H, dpr, k * unit);
  drawObjectFootprints(ctx, toPx, dpr);
  if (sw && sw.yaw != null && !quick.timerMode && !state.done) viewCone(ctx, cx, cy, sw.yaw, dpr, 0.38);
  youDot(ctx, cx, cy, dpr);
}

let lastDraw = 0;
function frameLoop(t) {
  if (state.mode === 'quick') quickTick(t);
  if (t - lastDraw > 66) {  // ~15 fps is plenty for the HUD
    lastDraw = t;
    if (state.mode === 'quick') {
      drawQuickMap(t);
      updateQuickGuide(t);
      if (quick.sweep && !els.sweepBox.hidden) drawStrip(els.sweepStrip, quick.sweep, t);
    } else {
      drawMinimap();
      updateGuide();
    }
  }
  requestAnimationFrame(frameLoop);
}

// ---------------------------------------------------------------- buttons

els.pauseBtn.addEventListener('click', () => {
  if (state.done) { resume(); return; }
  state.scanning = !state.scanning;
  syncButtons();
  log(state.scanning ? 'Resumed' : 'Paused');
});

function build() {
  if (!state.ws || state.ws.readyState !== 1 || state.building || state.done) return;
  state.building = true;
  state.scanning = false;
  syncButtons();
  setGuideStatic(state.mode === 'quick' ? 'Building the room and boxing every object…' : 'Building the final model from every frame…',
    state.mode === 'quick' ? 'one pass over all photos' : 'this can take a minute', 'scan');
  state.ws.send(JSON.stringify({ type: 'build' }));
}
els.buildBtn.addEventListener('click', build);

els.resumeBtn.addEventListener('click', resume);

function resume() {
  state.ws?.send(JSON.stringify({ type: 'resume' }));
  els.result.hidden = true;
  state.scanning = true;
  state.done = false;
  state.objects = [];
  if (layers.mesh) layers.mesh.visible = false;
  if (layers.points) layers.points.visible = true;
  if (layers.coverage) layers.coverage.visible = state.mode !== 'quick';
  replaceLayer('objects', null);
  if (state.mode === 'quick') startSweep();
  syncButtons();
  log('Back to scanning');
}

window.addEventListener('beforeunload', () => { state.closing = true; });
