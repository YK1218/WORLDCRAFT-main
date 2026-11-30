// Quick scan: stand in one spot and turn twice (tilted down, then tilted up). The phone's motion
// sensors decide when to take each photo, so guidance is instant and needs no 3D map.
//
// Directions are relative to where the phone pointed when the sweep started: yaw 0 = start,
// +90 = a quarter turn to the right (clockwise seen from above).

export const wrap180 = (a) => ((((a + 180) % 360) + 360) % 360) - 180;

export function makePlan(spot) {
  const corner = spot === 'corner';
  const step = corner ? 15 : 20;
  const centers = [];
  if (corner) for (let a = -60; a <= 60; a += step) centers.push(a);   // the room is in front of you
  else for (let a = 0; a < 360; a += step) centers.push(a);            // all the way round
  return {
    spot: corner ? 'corner' : 'middle',
    circular: !corner,
    step,
    window: corner ? 6 : 7,          // degrees either side of a photo direction
    pitchTol: 13,
    rings: [
      { pitch: -25, label: 'tilted down' },
      { pitch: 20, label: 'tilted up' },
    ],
    centers,
  };
}

const STEADY = 32;     // deg/s: slower than this gives sharp photos indoors
const TOO_FAST = 75;   // deg/s: tell the person to slow down

export class Sweep {
  constructor(plan) {
    this.plan = plan;
    this.status = plan.rings.map(() => plan.centers.map(() => 0));   // 0 empty, 1 sending, 2 done
    this.visited = plan.rings.map(() => plan.centers.map(() => false)); // pointed at, at the right tilt
    this.startHeading = null;
    this.t0 = null;
    this.tEnd = null;
    this.yaw = null;      // relative to start
    this.pitch = null;
    this.speed = 0;       // deg/s, smoothed
    this.dir = 1;         // +1 turning right, -1 left
    this.last = null;
    this.ringDoneAt = plan.rings.map(() => null);
  }

  start(heading, now) {
    this.startHeading = heading;
    this.t0 = now;
  }

  get started() { return this.startHeading != null; }

  update(heading, pitch, now) {
    if (!this.started || heading == null) return;
    const yaw = wrap180(heading - this.startHeading);
    if (this.last) {
      const dt = Math.max(1e-3, (now - this.last.t) / 1000);
      const dy = wrap180(yaw - this.last.yaw);
      const dp = pitch - this.last.pitch;
      const inst = Math.hypot(dy, dp) / dt;
      this.speed += (Math.min(inst, 400) - this.speed) * Math.min(1, dt * 8);
      if (Math.abs(dy) / dt > 6) this.dir += (Math.sign(dy) - this.dir) * Math.min(1, dt * 3);
    }
    this.last = { yaw, pitch, t: now };
    this.yaw = yaw;
    this.pitch = pitch;
    this.plan.rings.forEach((ring, r) => {
      if (Math.abs(pitch - ring.pitch) > this.plan.pitchTol) return;
      this.plan.centers.forEach((c, b) => {
        if (Math.abs(this.delta(c)) <= this.plan.window) this.visited[r][b] = true;
      });
    });
  }

  delta(center) {
    return this.plan.circular ? wrap180(center - this.yaw) : center - this.yaw;
  }

  ringIndex() {
    const r = this.status.findIndex((ring) => ring.some((s) => s !== 2));
    return r < 0 ? null : r;
  }

  /** Next photo direction. A direction you just passed without a photo (too fast, or blurry)
   *  comes first while it is close behind you, so you never need an extra full turn for it;
   *  otherwise the nearest missing one, preferring the way you are already turning. */
  target() {
    const r = this.ringIndex();
    if (r == null || this.yaw == null) return null;
    let best = null;
    this.plan.centers.forEach((c, b) => {
      if (this.status[r][b] !== 0) return;
      const d = this.delta(c);
      const missed = this.visited[r][b] && Math.abs(d) > this.plan.window && Math.abs(d) <= 60;
      const cost = missed ? Math.abs(d) - 1000
        : Math.abs(d) + (Math.sign(d) !== Math.sign(this.dir) && Math.abs(d) > this.plan.window * 2 ? 50 : 0);
      if (!best || cost < best.cost) best = { ring: r, bin: b, center: c, dYaw: d, cost, missed };
    });
    if (!best) return null;
    best.pitch = this.plan.rings[r].pitch;
    best.dPitch = best.pitch - this.pitch;
    return best;
  }

  /** A photo direction the phone is pointing at right now, held steady enough, not taken yet
   *  (in any ring, so a lucky early pass also counts). */
  shot() {
    if (this.yaw == null || this.speed > STEADY) return null;
    for (let r = 0; r < this.plan.rings.length; r++) {
      if (Math.abs(this.pitch - this.plan.rings[r].pitch) > this.plan.pitchTol) continue;
      for (let b = 0; b < this.plan.centers.length; b++) {
        if (this.status[r][b] !== 0) continue;
        if (Math.abs(this.delta(this.plan.centers[b])) <= this.plan.window) return { ring: r, bin: b };
      }
    }
    return null;
  }

  mark(ring, bin, s, now) {
    this.status[ring][bin] = s;
    if (s === 2 && this.status[ring].every((x) => x === 2) && this.ringDoneAt[ring] == null) this.ringDoneAt[ring] = now;
    if (this.complete() && this.tEnd == null) this.tEnd = now;
  }

  counts() {
    const total = this.plan.rings.length * this.plan.centers.length;
    let done = 0;
    this.status.forEach((ring) => ring.forEach((s) => { if (s === 2) done++; }));
    return { done, total };
  }

  complete() {
    return this.status.every((ring) => ring.every((s) => s === 2));
  }

  elapsed(now) {
    if (this.t0 == null) return 0;
    return ((this.tEnd ?? now) - this.t0) / 1000;
  }

  get tooFast() { return this.speed > TOO_FAST; }
  get steady() { return this.speed <= STEADY; }
}

export function fmtTime(s) {
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
}

/** Progress strip: one row per ring, one cell per photo direction, a marker where the phone points. */
export function drawStrip(canvas, sweep, now) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W = Math.round(canvas.clientWidth * dpr), H = Math.round(canvas.clientHeight * dpr);
  if (!W || !H) return;
  if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, W, H);
  const plan = sweep.plan;
  const n = plan.centers.length;
  const labelW = 26 * dpr;
  const gap = 2 * dpr;
  const rowH = (H - gap * 3) / 2;
  const cellW = (W - labelW - gap * (n + 1)) / n;
  const cur = sweep.ringIndex();
  const tgt = sweep.target();
  ctx.font = `600 ${10 * dpr}px "JetBrains Mono", monospace`;
  ctx.textBaseline = 'middle';
  plan.rings.forEach((ring, r) => {
    const rowY = r === 0 ? gap + rowH + gap : gap;   // the tilted-up ring on top, like the view
    ctx.fillStyle = r === cur ? '#E5EDEF' : '#8EA0A6';
    ctx.fillText(r === 0 ? '↘' : '↗', 6 * dpr, rowY + rowH / 2);
    plan.centers.forEach((_, b) => {
      const x = labelW + gap + b * (cellW + gap);
      const s = sweep.status[r][b];
      const isT = tgt && tgt.ring === r && tgt.bin === b;
      ctx.fillStyle = s === 2 ? 'rgba(79, 209, 197, 0.9)' : s === 1 ? 'rgba(79, 209, 197, 0.45)'
        : isT ? `rgba(255, 138, 61, ${0.55 + 0.35 * Math.sin(now / 160)})` : 'rgba(229, 237, 239, 0.12)';
      ctx.fillRect(x, rowY, cellW, rowH);
    });
  });
  // where the phone points now
  if (sweep.yaw != null) {
    const span = plan.circular ? 360 : (plan.centers[n - 1] - plan.centers[0] + plan.step);
    const start = plan.circular ? -plan.step / 2 : plan.centers[0] - plan.step / 2;
    let rel = sweep.yaw - start;
    if (plan.circular) rel = ((rel % 360) + 360) % 360;
    const f = rel / span;
    if (f >= -0.05 && f <= 1.05) {
      const x = labelW + gap + Math.max(0, Math.min(1, f)) * (W - labelW - 2 * gap);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillRect(x - 1.5 * dpr, 0, 3 * dpr, H);
    }
  }
}
