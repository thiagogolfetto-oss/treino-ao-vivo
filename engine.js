// Motor ao vivo do gym-form-model, portado de gymform/ (engine.py, exercises.py, criteria.py, calibration.py).
// Recebe um quadro por vez (pontos do MediaPipe) e devolve fase, repetições, avisos, notas e critérios.
// Roda no navegador e no Node (tests/parity.mjs compara com a versão Python).

// ---------------------------------------------------------------- pontos do MediaPipe Pose
export const P = {
  NOSE: 0, L_SHOULDER: 11, R_SHOULDER: 12, L_ELBOW: 13, R_ELBOW: 14, L_WRIST: 15, R_WRIST: 16,
  L_HIP: 23, R_HIP: 24, L_KNEE: 25, R_KNEE: 26, L_ANKLE: 27, R_ANKLE: 28, L_HEEL: 29, R_HEEL: 30,
  L_FOOT: 31, R_FOOT: 32,
};

// pose = {xy: [[x,y] x33] em unidades de altura da imagem (x já multiplicado pela proporção), vis: [33]}

// ---------------------------------------------------------------- geometria
const deg = r => r * 180 / Math.PI;
export function angle(a, b, c) {
  const bax = a[0] - b[0], bay = a[1] - b[1], bcx = c[0] - b[0], bcy = c[1] - b[1];
  const n = Math.hypot(bax, bay) * Math.hypot(bcx, bcy);
  if (n < 1e-9) return NaN;
  return deg(Math.acos(Math.max(-1, Math.min(1, (bax * bcx + bay * bcy) / n))));
}
export function angleFromVertical(top, bottom) {
  const vx = top[0] - bottom[0], vy = top[1] - bottom[1], n = Math.hypot(vx, vy);
  if (n < 1e-9) return NaN;
  return deg(Math.acos(Math.max(-1, Math.min(1, -vy / n))));
}
export const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
export const mid = (a, b) => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
function signedLineOffset(a, b, p) {
  const abx = b[0] - a[0], aby = b[1] - a[1], n = Math.hypot(abx, aby);
  if (n < 1e-9) return NaN;
  const t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / (n * n);
  return ((a[1] + t * aby) - p[1]) / n;
}
const sign = x => (x > 0 ? 1 : x < 0 ? -1 : 0);
function crossSign(o, a, b) {
  const ux = a[0] - o[0], uy = a[1] - o[1], vx = b[0] - o[0], vy = b[1] - o[1];
  return sign(ux * vy - uy * vx);
}

// ---------------------------------------------------------------- estatística (igual ao numpy)
export function percentile(arr, q) {
  const a = arr.filter(Number.isFinite).sort((x, y) => x - y);
  if (!a.length) return NaN;
  const pos = (a.length - 1) * q / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
  return a[lo] + (a[hi] - a[lo]) * (pos - lo);
}
const median = arr => percentile(arr, 50);
const mean = arr => arr.reduce((s, x) => s + x, 0) / arr.length;
const minOf = (frames, k) => Math.min(...frames.map(f => f[k]));
const maxOf = (frames, k) => Math.max(...frames.map(f => f[k]));
const arrOf = (frames, k) => frames.filter(f => k in f && Number.isFinite(f[k])).map(f => f[k]);
function bottom(frames, key = "s", frac = 0.15) {
  const s = frames.map(f => f[key]);
  const lo = Math.min(...s), hi = Math.max(...s);
  const thr = lo + frac * Math.max(hi - lo, 1e-6);
  return frames.filter(f => f[key] <= thr);
}

// ---------------------------------------------------------------- tipos
export class Fault { constructor(penalty, message, code = "") { Object.assign(this, { penalty, message, code }); } }
export function mainTip(rep) {
  if (!rep.faults.length) return "Execução correta";
  return rep.faults.reduce((b, f) => (f.penalty > b.penalty ? f : b)).message;
}

class Cue {
  constructor(onS = 0.2, holdS = 1.2) { this.onS = onS; this.holdS = holdS; this.cand = null; this.since = 0; this.shown = null; this.until = -1; }
  update(t, msg) {
    if (msg == null) this.cand = null;
    else if (msg !== this.cand) { this.cand = msg; this.since = t; }
    if (this.cand != null && t - this.since >= this.onS) { this.shown = this.cand; this.until = t + this.holdS; }
    if (this.shown != null && t > this.until) this.shown = null;
    return this.shown;
  }
}

// ---------------------------------------------------------------- base dos exercícios
class Exercise {
  constructor() { this.side = null; this.visL = 0; this.visR = 0; }
  static defaults = {
    camera: "", status: "beta", required: [], sideView: false, enter: 0, exit: 0, countMax: 0,
    minDur: 0.5, maxDur: 12, smooth: 0.5, timed: false, closeDelay: 0,
    ignoreLabel: "Movimento ignorado: não foi uma repetição completa",
  };
  liveCheck() { return null; }
  score() { return []; }
  accept() { return ""; }
  chooseSide(pose) {
    const v = pose.vis;
    const l = mean([P.L_SHOULDER, P.L_HIP, P.L_KNEE, P.L_ANKLE, P.L_ELBOW, P.L_WRIST].map(i => v[i]));
    const r = mean([P.R_SHOULDER, P.R_HIP, P.R_KNEE, P.R_ANKLE, P.R_ELBOW, P.R_WRIST].map(i => v[i]));
    this.visL = 0.9 * this.visL + 0.1 * l;
    this.visR = 0.9 * this.visR + 0.1 * r;
    if (this.side == null) this.side = l >= r ? "L" : "R";
    else if (this.side === "L" && this.visR > this.visL + 0.08) this.side = "R";
    else if (this.side === "R" && this.visL > this.visR + 0.08) this.side = "L";
    return this.side;
  }
  visible(pose) {
    if (!this.required.length) return true;
    return Math.min(...this.required.map(i => pose.vis[i])) > 0.4;
  }
  visibleIdx(pose, l, r) {
    const idx = this.chooseSide(pose) === "L" ? l : r;
    return Math.min(...idx.map(i => pose.vis[i])) > 0.4;
  }
}
// atributos de classe no estilo do Python: cfg(Classe, {...}) põe no prototype
function cfg(cls, o) { Object.assign(cls.prototype, o); return cls; }
cfg(Exercise, Exercise.defaults);

function sidePts(pose, side) {
  const p = i => pose.xy[i];
  return side === "L"
    ? { sh: p(P.L_SHOULDER), el: p(P.L_ELBOW), wr: p(P.L_WRIST), hip: p(P.L_HIP), knee: p(P.L_KNEE), ank: p(P.L_ANKLE), heel: p(P.L_HEEL), toe: p(P.L_FOOT) }
    : { sh: p(P.R_SHOULDER), el: p(P.R_ELBOW), wr: p(P.R_WRIST), hip: p(P.R_HIP), knee: p(P.R_KNEE), ank: p(P.R_ANKLE), heel: p(P.R_HEEL), toe: p(P.R_FOOT) };
}

// ---------------------------------------------------------------- agachamento
class Agachamento extends Exercise {
  constructor() { super(); this.hist = []; this.n = 0; this.ref = null; }
  metrics(pose) {
    const p = i => pose.xy[i];
    const [lh, rh, lk, rk] = [p(P.L_HIP), p(P.R_HIP), p(P.L_KNEE), p(P.R_KNEE)];
    const [la, ra, ls, rs] = [p(P.L_ANKLE), p(P.R_ANKLE), p(P.L_SHOULDER), p(P.R_SHOULDER)];
    const thigh = ((lk[1] - lh[1]) + (rk[1] - rh[1])) / 2;
    const shin = (dist(lk, la) + dist(rk, ra)) / 2;
    this.hist.push(thigh); if (this.hist.length > 240) this.hist.shift();
    this.n += 1;
    if (this.ref == null || this.n % 5 === 0) this.ref = percentile(this.hist, 85);
    const ankleW = Math.abs(la[0] - ra[0]);
    return {
      ankle_l: la, ankle_r: ra,
      thigh: thigh / Math.max(this.ref, 1e-6),
      knee_ratio: Math.abs(lk[0] - rk[0]) / Math.max(ankleW, 1e-6),
      feet_ratio: ankleW / Math.max(Math.abs(ls[0] - rs[0]), 1e-6),
      knee_angle: (angle(lh, lk, la) + angle(rh, rk, ra)) / 2,
      shin,
    };
  }
  signal(m) { return m.thigh; }
  liveCheck(m) { return m.s < 0.7 && m.knee_ratio < this.VALGUS ? "Joelhos para fora!" : null; }
  accept(frames, ctx) {
    const shin = median(frames.map(f => f.shin));
    for (const k of ["ankle_l", "ankle_r"]) {
      const xs = frames.map(f => f[k][0]), ys = frames.map(f => f[k][1]);
      const ptp = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
      if (ptp > 0.35 * shin) return "Ignorado: os pés saíram do lugar (andando ou se ajeitando)";
    }
    if (frames[0].t - (ctx.t0 ?? -1e9) < this.WARMUP && minOf(frames, "s") > this.DEPTH_HALF)
      return "Ignorado: ainda se ajeitando com a barra";
    return "";
  }
  score(frames, ctx) {
    const f = [];
    const depth = minOf(frames, "s");
    const knee = median(bottom(frames).map(b => b.knee_ratio));
    const feet = median(frames.map(fr => fr.feet_ratio));
    ctx.last_metrics = { profundidade: depth, joelhos: knee, pes: feet };
    if (knee < this.VALGUS) f.push(new Fault(3, "Joelhos entrando: empurre os joelhos para fora, na linha dos pés", "valgo"));
    if (depth > this.DEPTH_HALF) f.push(new Fault(3, "Meio agachamento: desça até a coxa ficar paralela ao chão", "raso"));
    else if (depth > this.DEPTH_OK) f.push(new Fault(1, "Quase lá: desça um pouco mais", "quase"));
    if (feet < this.FEET[0]) f.push(new Fault(2, "Pés muito juntos: afaste na largura dos ombros", "pes"));
    else if (feet > this.FEET[1]) f.push(new Fault(2, "Pés muito abertos", "pes"));
    return f;
  }
}
cfg(Agachamento, {
  key: "agachamento", name: "Agachamento", camera: "frente", status: "conferido",
  required: [P.L_HIP, P.R_HIP, P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE],
  enter: 0.85, exit: 0.90, countMax: 0.73, WARMUP: 1.5, DEPTH_OK: 0.25, DEPTH_HALF: 0.45, VALGUS: 0.90, FEET: [0.8, 2.0],
});

// ---------------------------------------------------------------- terra / stiff (de lado)
class Hinge extends Exercise {
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose));
    const facing = sign(s.toe[0] - s.heel[0]) || 1;
    const shin = dist(s.knee, s.ank);
    return {
      hip: angle(s.sh, s.hip, s.knee), knee: angle(s.hip, s.knee, s.ank), back: angleFromVertical(s.sh, s.hip),
      knee_toe: (s.knee[0] - s.toe[0]) * facing / Math.max(shin, 1e-6),
      vis: Math.min(pose.vis[P.L_HIP], pose.vis[P.R_HIP]),
    };
  }
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_HIP, P.L_KNEE, P.L_ANKLE], [P.R_SHOULDER, P.R_HIP, P.R_KNEE, P.R_ANKLE]); }
  signal(m) { return m.hip; }
}
cfg(Hinge, { sideView: true, camera: "lado", required: [] });

// coluna arredondada no terra: regressão logística calibrada no MyDeadlift (gymform/calibration.json)
const TERRA_COLUNA = {
  weights: { hip_min: 0.5437649863544967, knee_at_bottom: 0.33513073336143556, back_at_bottom: 0.8686015995449168, back_max: 0.20949973760514456, hip_minus_knee: -0.12206444444437806 },
  bias: -0.2016308881066077,
  mean: { hip_min: 45.99205615538313, knee_at_bottom: 111.13049055888409, back_at_bottom: 83.5754766069508, back_max: 87.270968526282, hip_minus_knee: -65.13843440350097 },
  std: { hip_min: 11.705510391201825, knee_at_bottom: 30.41521273181391, back_at_bottom: 18.99564509355305, back_max: 18.546168603734696, hip_minus_knee: 31.36069530678902 },
};
function deadliftRoundBack(frames) {
  const hip = frames.map(f => f.hip), knee = frames.map(f => f.knee), back = frames.map(f => f.back);
  let i = 0; hip.forEach((h, j) => { if (h < hip[i]) i = j; });
  const x = { hip_min: hip[i], knee_at_bottom: knee[i], back_at_bottom: back[i], back_max: Math.max(...back), hip_minus_knee: hip[i] - knee[i] };
  let z = TERRA_COLUNA.bias;
  for (const [k, w] of Object.entries(TERRA_COLUNA.weights)) z += w * (x[k] - TERRA_COLUNA.mean[k]) / TERRA_COLUNA.std[k];
  return z > 0;
}

class Terra extends Hinge {
  liveCheck(m) { return m.knee_toe > this.KNEE_TOE && m.hip < 130 ? "Joelhos para trás, quadril para trás!" : null; }
  score(frames, ctx) {
    const f = [], b = bottom(frames);
    const kt = Math.max(...b.map(x => x.knee_toe));
    const top = maxOf(frames, "s"), hipMin = minOf(frames, "s");
    ctx.last_metrics = { joelho_ponta_pe: kt, travamento: top, quadril_min: hipMin, tronco: median(b.map(x => x.back)), joelho_embaixo: median(b.map(x => x.knee)) };
    if (kt > this.KNEE_TOE) f.push(new Fault(3, "Joelhos passando da ponta dos pés: leve o quadril mais para trás", "joelho_pe"));
    if (deadliftRoundBack(frames)) f.push(new Fault(4, "Coluna arredondando: peito para cima e costas retas", "coluna"));
    if (top < this.LOCKOUT) f.push(new Fault(1, "Termine em pé: estenda o quadril por completo no alto", "travamento"));
    return f;
  }
}
cfg(Terra, { key: "terra", name: "Levantamento terra", status: "conferido", enter: 145, exit: 152, countMax: 125, minDur: 0.3, closeDelay: 1.0, LOCKOUT: 165, KNEE_TOE: 0.33 });

class Stiff extends Hinge {
  accept(frames) { return minOf(frames, "knee") < this.KNEE_MIN ? "Ignorado: pegar ou devolver a barra (joelhos dobrados demais para stiff)" : ""; }
  liveCheck(m) { return m.knee < this.KNEE_BENT && m.hip < 140 ? "Joelhos quase estendidos!" : null; }
  score(frames, ctx) {
    const f = [];
    const knee = percentile(arrOf(frames, "knee"), 10), hipMin = minOf(frames, "s"), top = maxOf(frames, "s");
    ctx.last_metrics = { joelho_min: knee, quadril_min: hipMin, travamento: top };
    if (knee < this.KNEE_BENT) f.push(new Fault(2, "Joelhos dobrando demais: no stiff eles ficam quase estendidos", "joelho"));
    if (hipMin > this.SHORT) f.push(new Fault(2, "Amplitude curta: leve o quadril mais para trás e desça mais", "amplitude"));
    if (top < this.LOCKOUT) f.push(new Fault(1, "Termine em pé: estenda o quadril por completo", "travamento"));
    return f;
  }
}
cfg(Stiff, { key: "stiff", name: "Stiff", enter: 150, exit: 160, countMax: 130, minDur: 0.6, KNEE_MIN: 125, KNEE_BENT: 140, SHORT: 115, LOCKOUT: 165, ignoreLabel: "Movimento ignorado: não chegou a ser uma repetição" });

// ---------------------------------------------------------------- rosca
class Rosca extends Exercise {
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_ELBOW, P.L_WRIST, P.L_HIP], [P.R_SHOULDER, P.R_ELBOW, P.R_WRIST, P.R_HIP]); }
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose));
    return { elbow: angle(s.sh, s.el, s.wr), drift: angle(s.el, s.sh, s.hip), lean: angleFromVertical(s.sh, s.hip) };
  }
  signal(m) { return m.elbow; }
  liveCheck(m) {
    if (this.lean0 != null && m.lean - this.lean0 > this.LEAN) return "Firme o tronco!";
    if (m.drift > this.ELBOW_DRIFT) return "Cotovelo colado no corpo!";
    return null;
  }
  score(frames, ctx) {
    const f = [];
    const top = minOf(frames, "s"), drift = percentile(arrOf(frames, "drift"), 90);
    const lean = arrOf(frames, "lean");
    const leanD = lean.length ? Math.max(...lean) - Math.min(...lean.slice(0, 3)) : 0;
    ctx.last_metrics = { cotovelo_topo: top, cotovelo_solto: drift, balanco: leanD };
    this.lean0 = lean.length ? median(lean.slice(0, 3)) : null;
    if (top > this.TOP_HALF) f.push(new Fault(3, "Meia repetição: suba o peso até perto do ombro", "amplitude"));
    else if (top > this.TOP_SHORT) f.push(new Fault(2, "Amplitude curta: suba até o fim", "amplitude"));
    if (drift > this.ELBOW_DRIFT) f.push(new Fault(3, "Cotovelo saindo do lugar: mantenha colado ao corpo", "cotovelo"));
    if (leanD > this.LEAN) f.push(new Fault(3, "Balanço do tronco: não jogue o corpo para trás", "balanco"));
    return f;
  }
}
cfg(Rosca, { key: "rosca", name: "Rosca bíceps", camera: "lado", status: "conferido", sideView: true, enter: 115, exit: 132, countMax: 100, minDur: 0.5, TOP_SHORT: 75, TOP_HALF: 90, ELBOW_DRIFT: 30, LEAN: 14 });

// ---------------------------------------------------------------- afundo
class Afundo extends Exercise {
  metrics(pose) {
    const p = i => pose.xy[i];
    const lk = angle(p(P.L_HIP), p(P.L_KNEE), p(P.L_ANKLE)), rk = angle(p(P.R_HIP), p(P.R_KNEE), p(P.R_ANKLE));
    const facing = sign(p(P.L_FOOT)[0] - p(P.L_HEEL)[0] + p(P.R_FOOT)[0] - p(P.R_HEEL)[0]) || 1;
    const frontL = (p(P.L_ANKLE)[0] - p(P.R_ANKLE)[0]) * facing > 0;
    const [knee, toe, ank] = frontL ? [P.L_KNEE, P.L_FOOT, P.L_ANKLE] : [P.R_KNEE, P.R_FOOT, P.R_ANKLE];
    const shin = dist(p(knee), p(ank));
    const sh = mid(p(P.L_SHOULDER), p(P.R_SHOULDER)), hp = mid(p(P.L_HIP), p(P.R_HIP));
    return {
      knee: Math.min(lk, rk), front_knee: frontL ? lk : rk,
      knee_toe: (p(knee)[0] - p(toe)[0]) * facing / Math.max(shin, 1e-6),
      torso: angleFromVertical(sh, hp),
    };
  }
  signal(m) { return m.front_knee; }
  liveCheck(m) {
    if (m.knee_toe > this.KNEE_TOE && m.s < 130) return "Joelho da frente não passa da ponta do pé!";
    if (m.torso > this.TORSO) return "Tronco reto!";
    return null;
  }
  score(frames, ctx) {
    const f = [], b = bottom(frames);
    const depth = minOf(frames, "s"), kt = median(b.map(x => x.knee_toe)), torso = median(b.map(x => x.torso));
    ctx.last_metrics = { joelho_frente: depth, joelho_ponta_pe: kt, tronco: torso };
    if (depth > this.DEPTH) f.push(new Fault(3, "Pouca profundidade: desça até o joelho de trás quase tocar o chão", "raso"));
    if (kt > this.KNEE_TOE) f.push(new Fault(2, "Joelho da frente passando da ponta do pé: dê um passo mais longo", "joelho_pe"));
    if (torso > this.TORSO) f.push(new Fault(2, "Tronco inclinado: mantenha o peito para cima", "tronco"));
    return f;
  }
}
cfg(Afundo, { key: "afundo", name: "Afundo", camera: "lado", status: "conferido", required: [P.L_HIP, P.R_HIP, P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE], enter: 150, exit: 160, countMax: 125, minDur: 0.6, DEPTH: 105, KNEE_TOE: -0.08, TORSO: 25 });

// ---------------------------------------------------------------- prancha (nota por janela de 5 s)
class Prancha extends Exercise {
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_HIP, P.L_ANKLE], [P.R_SHOULDER, P.R_HIP, P.R_ANKLE]); }
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose));
    return { line: angle(s.sh, s.hip, s.ank), hip_off: signedLineOffset(s.sh, s.ank, s.hip), body: angleFromVertical(s.sh, s.ank) };
  }
  signal(m) { return m.hip_off; }
  holding(m) { return m.body > 55; }
  frameOk(m) {
    if (m.hip_off > this.HIGH) return [false, "Abaixe o quadril!"];
    if (m.hip_off < this.LOW) return [false, "Suba o quadril!"];
    return [true, null];
  }
  windowFaults(win, frac) {
    if (frac >= 0.9) return [];
    const low = win.filter(w => w[2] === "Suba o quadril!").length, high = win.filter(w => w[2] === "Abaixe o quadril!").length;
    const msg = low >= high ? "Quadril caído: suba o quadril até alinhar ombro e tornozelo" : "Quadril alto: abaixe o quadril até alinhar ombro e tornozelo";
    return [new Fault(Math.round(100 * (1 - frac)) / 10, msg, "linha")];
  }
}
cfg(Prancha, { key: "prancha", name: "Prancha", camera: "lado", status: "conferido", sideView: true, timed: true, windowS: 5, HIGH: 0.127, LOW: -0.017 });

// ---------------------------------------------------------------- flexão
class Flexao extends Exercise {
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_ELBOW, P.L_WRIST, P.L_HIP, P.L_ANKLE], [P.R_SHOULDER, P.R_ELBOW, P.R_WRIST, P.R_HIP, P.R_ANKLE]); }
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose));
    return { elbow: angle(s.sh, s.el, s.wr), line: angle(s.sh, s.hip, s.ank), hip_off: signedLineOffset(s.sh, s.ank, s.hip), body: angleFromVertical(s.sh, s.ank) };
  }
  signal(m) { return m.body > 50 ? m.elbow : 180; }
  liveCheck(m) { return m.line < this.LINE ? (m.hip_off < 0 ? "Suba o quadril!" : "Abaixe o quadril!") : null; }
  score(frames, ctx) {
    const f = [], depth = minOf(frames, "s"), line = percentile(arrOf(frames, "line"), 10);
    ctx.last_metrics = { cotovelo_min: depth, linha_corpo: line };
    if (depth > this.DEPTH) f.push(new Fault(3, "Desça mais: o cotovelo deve chegar a 90°", "raso"));
    if (line < this.LINE) f.push(new Fault(3, "Corpo fora da linha: firme o abdômen e o quadril", "linha"));
    return f;
  }
}
cfg(Flexao, { key: "flexao", name: "Flexão de braço", camera: "lado", sideView: true, enter: 140, exit: 150, countMax: 115, minDur: 0.5, DEPTH: 100, LINE: 160 });

// ---------------------------------------------------------------- desenvolvimento
class Desenvolvimento extends Exercise {
  metrics(pose) {
    const p = i => pose.xy[i];
    const ls = p(P.L_SHOULDER), rs = p(P.R_SHOULDER), lw = p(P.L_WRIST), rw = p(P.R_WRIST);
    const torso = dist(mid(ls, rs), mid(p(P.L_HIP), p(P.R_HIP)));
    const shY = (ls[1] + rs[1]) / 2;
    return {
      wrist: ((lw[1] + rw[1]) / 2 - shY) / Math.max(torso, 1e-6),
      elbow: (angle(ls, p(P.L_ELBOW), lw) + angle(rs, p(P.R_ELBOW), rw)) / 2,
      asym: Math.abs(lw[1] - rw[1]) / Math.max(torso, 1e-6),
    };
  }
  signal(m) { return m.wrist; }
  liveCheck(m) { return m.asym > this.ASYM ? "Suba os dois lados juntos!" : null; }
  score(frames, ctx) {
    const f = [], top = bottom(frames);
    const lock = Math.max(...top.map(b => b.elbow)), asym = median(top.map(b => b.asym));
    ctx.last_metrics = { cotovelo_topo: lock, assimetria: asym };
    if (lock < this.LOCK) f.push(new Fault(2, "Estenda os braços por completo no alto", "travamento"));
    if (asym > this.ASYM) f.push(new Fault(2, "Lados desnivelados: suba os dois braços juntos", "assimetria"));
    return f;
  }
}
cfg(Desenvolvimento, { key: "desenvolvimento", name: "Desenvolvimento", camera: "frente", required: [P.L_SHOULDER, P.R_SHOULDER, P.L_ELBOW, P.R_ELBOW, P.L_WRIST, P.R_WRIST], enter: -0.55, exit: -0.45, countMax: -0.80, LOCK: 155, ASYM: 0.15 });

// ---------------------------------------------------------------- elevação lateral
class ElevacaoLateral extends Exercise {
  metrics(pose) {
    const p = i => pose.xy[i];
    const la = angle(p(P.L_HIP), p(P.L_SHOULDER), p(P.L_ELBOW)), ra = angle(p(P.R_HIP), p(P.R_SHOULDER), p(P.R_ELBOW));
    return { abd: (la + ra) / 2, asym: Math.abs(la - ra) };
  }
  signal(m) { return 90 - m.abd; }
  liveCheck(m) {
    if (m.abd > this.HIGH_TOP) return "Pare na linha do ombro!";
    if (m.asym > this.ASYM && m.abd > 45) return "Suba os dois braços juntos!";
    return null;
  }
  score(frames, ctx) {
    const f = [], top = maxOf(frames, "abd"), asym = median(bottom(frames).map(b => b.asym));
    ctx.last_metrics = { abertura_max: top, assimetria: asym };
    if (top < this.LOW_TOP) f.push(new Fault(2, "Amplitude curta: suba até a linha do ombro", "amplitude"));
    else if (top > this.HIGH_TOP) f.push(new Fault(2, "Passou da linha do ombro: pare na altura do ombro", "alto"));
    if (asym > this.ASYM) f.push(new Fault(2, "Braços desnivelados: suba os dois juntos", "assimetria"));
    return f;
  }
}
cfg(ElevacaoLateral, { key: "elevacao_lateral", name: "Elevação lateral", camera: "frente", required: [P.L_SHOULDER, P.R_SHOULDER, P.L_ELBOW, P.R_ELBOW, P.L_HIP, P.R_HIP], enter: 55, exit: 65, countMax: 30, LOW_TOP: 75, HIGH_TOP: 110, ASYM: 20 });

// ---------------------------------------------------------------- remada
class Remada extends Exercise {
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_ELBOW, P.L_WRIST, P.L_HIP], [P.R_SHOULDER, P.R_ELBOW, P.R_WRIST, P.R_HIP]); }
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose));
    return { elbow: angle(s.sh, s.el, s.wr), torso_h: 90 - angleFromVertical(s.sh, s.hip) };
  }
  signal(m) { return m.torso_h < 70 ? m.elbow : 180; }
  liveCheck(m) { return m.torso_h > this.UPRIGHT ? "Incline mais o tronco!" : null; }
  score(frames, ctx) {
    const f = [], pull = minOf(frames, "s"), th = arrOf(frames, "torso_h");
    const upright = median(th), swing = Math.max(...th) - Math.min(...th);
    ctx.last_metrics = { cotovelo_min: pull, tronco: upright, balanco: swing };
    if (pull > this.PULL) f.push(new Fault(2, "Puxe mais: traga o cotovelo além da linha do tronco", "amplitude"));
    if (upright > this.UPRIGHT) f.push(new Fault(2, "Tronco em pé demais: incline mais à frente", "tronco"));
    if (swing > this.SWING) f.push(new Fault(3, "Tronco balançando: puxe só com os braços e as costas", "balanco"));
    return f;
  }
}
cfg(Remada, { key: "remada", name: "Remada curvada", camera: "lado", sideView: true, enter: 140, exit: 145, countMax: 110, minDur: 0.5, PULL: 90, UPRIGHT: 50, SWING: 12 });

// ---------------------------------------------------------------- exercícios do Projeto Verão
class BarraFixa extends Exercise {
  metrics(pose) {
    const p = i => pose.xy[i];
    const ls = p(P.L_SHOULDER), rs = p(P.R_SHOULDER), lw = p(P.L_WRIST), rw = p(P.R_WRIST);
    const torso = dist(mid(ls, rs), mid(p(P.L_HIP), p(P.R_HIP)));
    const hip = mid(p(P.L_HIP), p(P.R_HIP)), ank = mid(p(P.L_ANKLE), p(P.R_ANKLE));
    return {
      elbow: (angle(ls, p(P.L_ELBOW), lw) + angle(rs, p(P.R_ELBOW), rw)) / 2,
      chin: (p(P.NOSE)[1] - (lw[1] + rw[1]) / 2) / Math.max(torso, 1e-6),
      swing: Math.abs(ank[0] - hip[0]) / Math.max(torso, 1e-6),
      knee: (angle(p(P.L_HIP), p(P.L_KNEE), p(P.L_ANKLE)) + angle(p(P.R_HIP), p(P.R_KNEE), p(P.R_ANKLE))) / 2,
    };
  }
  signal(m) { return m.elbow; }
  liveCheck(m) { return m.swing > this.KIP ? "Sem chutar as pernas!" : null; }
  score(frames, ctx) {
    const f = [], chin = minOf(frames, "chin"), hang = ctx.pre_max ?? 180, swing = percentile(arrOf(frames, "swing"), 90);
    ctx.last_metrics = { queixo: chin, braco_embaixo: hang, balanco: swing };
    if (chin > this.CHIN) f.push(new Fault(3, "O queixo não passou da barra: leve o peito até a barra", "queixo"));
    if (hang < this.HANG) f.push(new Fault(2, "Comece com o braço quase estendido", "extensao"));
    if (swing > this.KIP) f.push(new Fault(3, "Chute de pernas: suba só com as costas e os braços", "kipping"));
    return f;
  }
}
cfg(BarraFixa, { key: "barra_fixa", name: "Barra fixa", camera: "frente ou de costas", required: [P.L_SHOULDER, P.R_SHOULDER, P.L_ELBOW, P.R_ELBOW, P.L_WRIST, P.R_WRIST], enter: 140, exit: 150, countMax: 110, minDur: 0.6, HANG: 155, CHIN: 0, KIP: 0.35 });

class Paralela extends Exercise {
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_ELBOW, P.L_WRIST], [P.R_SHOULDER, P.R_ELBOW, P.R_WRIST]); }
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose)), upper = dist(s.sh, s.el);
    return { elbow: angle(s.sh, s.el, s.wr), sh_el: (s.el[1] - s.sh[1]) / Math.max(upper, 1e-6) };
  }
  signal(m) { return m.elbow; }
  score(frames, ctx) {
    const f = [], depth = minOf(frames, "sh_el"), lock = Math.max(ctx.pre_max ?? 180, maxOf(frames, "s"));
    ctx.last_metrics = { ombro_cotovelo: depth, cotovelo_min: minOf(frames, "s"), travamento: lock };
    if (depth > this.SHALLOW) f.push(new Fault(3, "Desça até o ombro ficar na altura do cotovelo", "raso"));
    else if (depth < -this.DEEP) f.push(new Fault(2, "Desceu demais: o ombro rola para a frente", "fundo"));
    if (lock < this.LOCK) f.push(new Fault(1, "Estenda os braços por completo em cima", "travamento"));
    return f;
  }
}
cfg(Paralela, { key: "paralela", name: "Paralela", camera: "lado", sideView: true, enter: 145, exit: 155, countMax: 125, minDur: 0.6, SHALLOW: 0.10, DEEP: 0.30, LOCK: 160 });

class KettlebellSwing extends Hinge {
  metrics(pose) {
    const m = super.metrics(pose), s = sidePts(pose, this.side);
    const facing = sign(s.toe[0] - s.heel[0]) || 1, torso = dist(s.sh, s.hip);
    m.lean_back = (s.hip[0] - s.sh[0]) * facing / Math.max(torso, 1e-6);
    m.wrist_up = (s.sh[1] - s.wr[1]) / Math.max(torso, 1e-6);
    return m;
  }
  score(frames, ctx) {
    const f = [], knee = median(bottom(frames).map(b => b.knee)), top = maxOf(frames, "s"), lean = Math.max(...arrOf(frames, "lean_back"));
    ctx.last_metrics = { joelho_embaixo: knee, quadril_alto: top, tronco_para_tras: lean };
    if (knee < this.SQUAT_KNEE) f.push(new Fault(3, "Agachou em vez de dobrar o quadril: o movimento vem do quadril", "agachou"));
    if (top < this.LOCK) f.push(new Fault(2, "Estenda o quadril por completo no alto e contraia o glúteo", "travamento"));
    if (lean > this.LEAN_BACK) f.push(new Fault(2, "Não jogue o tronco para trás no alto", "tronco"));
    return f;
  }
}
cfg(KettlebellSwing, { key: "kb_swing", name: "Kettlebell swing", enter: 150, exit: 160, countMax: 135, minDur: 0.4, closeDelay: 0.4, SQUAT_KNEE: 120, LOCK: 165, LEAN_BACK: 0.17 });

class Hiperextensao extends Hinge {
  constructor() { super(); this.flexSign = null; }
  metrics(pose) {
    const m = super.metrics(pose), s = sidePts(pose, this.side);
    const sg = crossSign(s.hip, s.knee, s.sh);
    if (m.hip < 130) this.flexSign = sg;
    const flex = this.flexSign != null ? this.flexSign : sg;
    m.hip_signed = sg === flex ? m.hip : 360 - m.hip;
    return m;
  }
  signal(m) { return m.hip_signed; }
  score(frames, ctx) {
    const f = [], hipMin = minOf(frames, "s"), hyper = Math.max(0, maxOf(frames, "hip_signed") - 180);
    ctx.last_metrics = { quadril_min: hipMin, hiperextensao: hyper };
    if (hipMin > this.SHORT) f.push(new Fault(2, "Desça mais, dobrando no quadril", "amplitude"));
    if (hyper > this.HYPER) f.push(new Fault(3, "Não hiperestenda a lombar no topo: pare com o corpo reto", "hiper"));
    return f;
  }
}
cfg(Hiperextensao, { key: "hiperextensao", name: "Hiperextensão de quadril (45°)", enter: 150, exit: 160, countMax: 135, minDur: 0.6, closeDelay: 0.5, SHORT: 115, HYPER: 12 });

class AfundoBulgaro extends Afundo {
  metrics(pose) {
    const m = super.metrics(pose), p = i => pose.xy[i];
    const leftFront = p(P.L_ANKLE)[1] > p(P.R_ANKLE)[1];
    const [hip, knee, ank] = leftFront ? [P.L_HIP, P.L_KNEE, P.L_ANKLE] : [P.R_HIP, P.R_KNEE, P.R_ANKLE];
    m.front_knee = angle(p(hip), p(knee), p(ank));
    m.knee_toe = -1;   // no plano dele o joelho pode passar da ponta do pé
    return m;
  }
  liveCheck(m) { return m.torso > this.TORSO ? "Tronco mais vertical!" : null; }
}
cfg(AfundoBulgaro, { key: "bulgaro", name: "Afundo búlgaro", status: "beta", DEPTH: 100, TORSO: 20 });

class Zercher extends Agachamento {}
cfg(Zercher, { key: "zercher", name: "Agachamento zercher", status: "beta" });
class RoscaMartelo extends Rosca {}
cfg(RoscaMartelo, { key: "rosca_martelo", name: "Rosca martelo", status: "beta" });
class RoscaScott extends Rosca {
  liveCheck() { return null; }
  score(frames, ctx) {
    const f = [], top = minOf(frames, "s"), bot = ctx.pre_max ?? 180;
    ctx.last_metrics = { cotovelo_topo: top, cotovelo_embaixo: bot };
    if (top > this.TOP_HALF) f.push(new Fault(3, "Meia repetição: suba o peso até perto do ombro", "amplitude"));
    else if (top > this.TOP_SHORT) f.push(new Fault(2, "Amplitude curta: suba até o fim", "amplitude"));
    if (bot < this.BOTTOM) f.push(new Fault(2, "Desça até quase estender o braço", "extensao"));
    return f;
  }
}
cfg(RoscaScott, { key: "rosca_scott", name: "Rosca Scott", status: "beta", BOTTOM: 140 });
class PendlayRow extends Remada {}
cfg(PendlayRow, { key: "pendlay", name: "Pendlay row", UPRIGHT: 30, SWING: 12 });
class GorillaRow extends Remada {}
cfg(GorillaRow, { key: "gorilla_row", name: "Gorilla row", UPRIGHT: 35 });
class DesenvolvimentoBarra extends Desenvolvimento {}
cfg(DesenvolvimentoBarra, { key: "desenvolvimento_barra", name: "Desenvolvimento com barra" });

// ---------------------------------------------------------------- CrossFit (julgado como nas competições)
// Porte de gymform/crossfit.py. Repetição válida = 10; "no rep" = falha com penalidade 10 (nota 0) e o motivo;
// dicas de técnica entram com penalidade 0 e a repetição continua valendo.
const NO = (msg, code) => new Fault(10, msg, code);
const TIP = (msg, code) => new Fault(0, msg, code);
const firstMin = (frames, k) => frames.reduce((b, f) => (f[k] < b[k] ? f : b));
function cfTorso(pose) {
  const p = i => pose.xy[i];
  return Math.max(dist(mid(p(P.L_SHOULDER), p(P.R_SHOULDER)), mid(p(P.L_HIP), p(P.R_HIP))), 1e-6);
}
function chinY(pose) {
  const mouth = (pose.xy[9][1] + pose.xy[10][1]) / 2;
  return mouth + (mouth - pose.xy[P.NOSE][1]);
}
function cfCommon(pose) {
  const p = i => pose.xy[i];
  const ls = p(P.L_SHOULDER), rs = p(P.R_SHOULDER), lw = p(P.L_WRIST), rw = p(P.R_WRIST);
  const torso = cfTorso(pose), shY = (ls[1] + rs[1]) / 2;
  return {
    knee: (angle(p(P.L_HIP), p(P.L_KNEE), p(P.L_ANKLE)) + angle(p(P.R_HIP), p(P.R_KNEE), p(P.R_ANKLE))) / 2,
    lean: angleFromVertical(mid(ls, rs), mid(p(P.L_HIP), p(P.R_HIP))),
    elbow_l: angle(ls, p(P.L_ELBOW), lw), elbow_r: angle(rs, p(P.R_ELBOW), rw),
    wr_l: (lw[1] - shY) / torso, wr_r: (rw[1] - shY) / torso,
    over_l: lw[1] < p(P.NOSE)[1] ? 1 : 0, over_r: rw[1] < p(P.NOSE)[1] ? 1 : 0,
    torso,
  };
}
const LEGS_EXT = 0.93;
const extended = (f, knee = 160, lean = 25) => f.knee >= knee && f.lean <= lean && (f.legs ?? 1) >= LEGS_EXT;
function lockedOverhead(f, side = null, elbow = 158, high = -0.75) {
  return (side == null ? ["l", "r"] : [side]).every(s => f[`elbow_${s}`] >= elbow && f[`over_${s}`] > 0.5 && f[`wr_${s}`] <= high);
}
const CF_BASE = { judge: true, status: "beta", ignoreLabel: "Movimento incompleto: nem chegou a ser uma tentativa" };
class CFExercise extends Exercise {}
cfg(CFExercise, CF_BASE);

// agachamentos
class CFSquat extends Agachamento {
  metrics(pose) { return { ...super.metrics(pose), ...cfCommon(pose) }; }
  visible(pose) { return Math.min(...[P.L_HIP, P.R_HIP, P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE].map(i => pose.vis[i])) > 0.4; }
  liveCheck() { return null; }
  squatFaults(frames, ctx) {
    const f = [];
    const depth = minOf(frames, "s"), top = maxOf(frames, "s"), kneeTop = maxOf(frames, "knee");
    const kneeRatio = median(bottom(frames).map(b => b.knee_ratio));
    ctx.last_metrics = { profundidade: depth, alto: top, joelho_alto: kneeTop, joelhos: kneeRatio };
    if (depth > this.DEPTH_CF) f.push(NO("No rep: o quadril não passou abaixo do joelho", "cf_profundidade"));
    if (top < this.TOP || kneeTop < 160) f.push(NO("No rep: faltou estender quadril e joelhos no alto", "cf_extensao"));
    if (kneeRatio < this.VALGUS) f.push(TIP("Dica: joelhos entrando, empurre para fora", "tecnica_joelho"));
    return f;
  }
  score(frames, ctx) { return this.squatFaults(frames, ctx); }
}
cfg(CFSquat, { ...CF_BASE, key: "cf_air_squat", name: "Air squat", camera: "frente ou lado", DEPTH_CF: 0.05, TOP: 0.95, closeDelay: 0.5 });
class CFFrontSquat extends CFSquat {}
cfg(CFFrontSquat, { key: "cf_front_squat", name: "Front squat" });
class CFOverheadSquat extends CFSquat {
  score(frames, ctx) {
    const f = this.squatFaults(frames, ctx);
    if (mean(frames.map(fr => (lockedOverhead(fr, null, 150) ? 1 : 0))) < 0.9)
      f.push(NO("No rep: a barra tem que ficar travada acima da cabeça a repetição inteira", "cf_lockout"));
    return f;
  }
}
cfg(CFOverheadSquat, { key: "cf_overhead_squat", name: "Overhead squat" });
class CFThruster extends CFSquat {
  score(frames, ctx) {
    const f = this.squatFaults(frames, ctx).filter(x => x.code !== "cf_extensao");
    if (!frames.some(fr => lockedOverhead(fr) && extended(fr)))
      f.push(NO("No rep: termine com braços, quadril e joelhos estendidos e a barra acima da cabeça", "cf_lockout"));
    return f;
  }
}
cfg(CFThruster, { key: "cf_thruster", name: "Thruster", closeDelay: 0.8 });
class CFWallBall extends CFSquat {
  score(frames, ctx) {
    const f = this.squatFaults(frames, ctx).filter(x => x.code !== "cf_extensao");
    if (!frames.some(fr => fr.over_l > 0.5 && fr.over_r > 0.5))
      f.push(NO("No rep: a bola não foi lançada (mãos não passaram da cabeça)", "cf_lancamento"));
    return f;
  }
}
cfg(CFWallBall, { key: "cf_wall_ball", name: "Wall-ball", closeDelay: 0.7 });

// levantamentos: sinal = altura da mão mais alta em relação ao ombro (troncos)
class WristLift extends CFExercise {
  constructor() { super(); this.legRef = 0; }
  metrics(pose) {
    const p = i => pose.xy[i];
    const m = cfCommon(pose);
    const leg = (p(P.L_ANKLE)[1] + p(P.R_ANKLE)[1]) / 2 - (p(P.L_HIP)[1] + p(P.R_HIP)[1]) / 2;
    this.legRef = Math.max(leg, this.legRef * 0.9995);
    m.legs = this.legRef > 1e-6 ? leg / this.legRef : 1;
    m.wr = Math.min(m.wr_l, m.wr_r);
    m.hand = m.wr_l <= m.wr_r ? "l" : "r";
    const kn = (p(P.L_KNEE)[1] + p(P.R_KNEE)[1]) / 2, an = (p(P.L_ANKLE)[1] + p(P.R_ANKLE)[1]) / 2;
    m.floor = Math.max(p(P.L_WRIST)[1], p(P.R_WRIST)[1]) >= (kn + an) / 2 ? 1 : 0;
    return m;
  }
  signal(m) { return m.wr; }
}
cfg(WristLift, { required: [P.L_SHOULDER, P.R_SHOULDER, P.L_WRIST, P.R_WRIST, P.L_HIP, P.R_HIP] });
class FromFloor extends WristLift {
  constructor() { super(); this.touched = false; }
  metrics(pose) { const m = super.metrics(pose); if (m.floor > 0.5) this.touched = true; return m; }
  floorFault(msg) { const t = this.touched; this.touched = false; return t ? [] : [NO(msg, "cf_chao")]; }
}
class CFShoulderToOverhead extends WristLift {
  score(frames, ctx) {
    ctx.last_metrics = { mao_min: minOf(frames, "wr") };
    return frames.some(fr => lockedOverhead(fr) && extended(fr)) ? []
      : [NO("No rep: trave os braços acima da cabeça com quadril e joelhos estendidos", "cf_lockout")];
  }
}
cfg(CFShoulderToOverhead, { key: "cf_s2oh", name: "Shoulder-to-overhead / jerk", camera: "frente ou lado", enter: -0.55, exit: -0.45, countMax: -0.80, minDur: 0.4 });
class CFKettlebellSwing extends WristLift {
  score(frames, ctx) {
    ctx.last_metrics = { mao_min: minOf(frames, "wr") };
    if (!frames.some(fr => lockedOverhead(fr, null, 150))) return [NO("No rep: o kettlebell tem que passar acima da cabeça com os braços estendidos", "cf_lockout")];
    if (!frames.some(fr => lockedOverhead(fr, null, 150) && extended(fr))) return [NO("No rep: quadril e joelhos estendidos no alto", "cf_extensao")];
    return [];
  }
}
cfg(CFKettlebellSwing, { key: "cf_kb_swing", name: "Kettlebell swing americano", camera: "lado", enter: 0.40, exit: 0.60, countMax: 0.0, minDur: 0.4 });
class CFDumbbellSnatch extends FromFloor {
  constructor() { super(); this.lastHand = null; }
  score(frames, ctx) {
    const f = this.floorFault("No rep: o halter tem que tocar o chão (as duas pontas) antes de cada repetição");
    const top = firstMin(frames, "wr"), hand = top.hand;
    ctx.last_metrics = { mao_min: top.wr, braco: hand };
    if (!frames.some(fr => lockedOverhead(fr, hand) && extended(fr))) f.push(NO("No rep: trave o braço acima da cabeça com quadril e joelhos estendidos", "cf_lockout"));
    if (this.lastHand === hand) f.push(NO("No rep: alterne o braço a cada repetição", "cf_alternar"));
    if (!f.length) this.lastHand = hand;
    return f;
  }
}
cfg(CFDumbbellSnatch, { key: "cf_db_snatch", name: "Dumbbell snatch", camera: "frente ou lado", enter: 0.60, exit: 0.90, countMax: -0.40, minDur: 0.4 });
class CFClean extends FromFloor {
  score(frames, ctx) {
    const f = this.floorFault("No rep: a barra tem que sair do chão (hang clean não vale aqui)");
    ctx.last_metrics = { mao_min: minOf(frames, "wr") };
    if (!frames.some(fr => fr.wr_l <= this.RACK && fr.wr_r <= this.RACK && extended(fr)))
      f.push(NO("No rep: termine em pé, quadril e joelhos estendidos, barra apoiada nos ombros", "cf_extensao"));
    return f;
  }
}
cfg(CFClean, { key: "cf_clean", name: "Clean", camera: "frente ou lado", enter: 0.70, exit: 0.90, countMax: 0.40, minDur: 0.4, RACK: 0.35 });
class CFDeadlift extends Hinge {
  metrics(pose) {
    const m = super.metrics(pose);
    const s = sidePts(pose, this.side);
    const facing = sign(s.toe[0] - s.heel[0]) || 1;
    m.sh_bar = (s.sh[0] - s.wr[0]) * facing / Math.max(dist(s.sh, s.hip), 1e-6);
    return m;
  }
  score(frames, ctx) {
    const f = [];
    const hip = maxOf(frames, "s");
    const top = frames.filter(fr => fr.s >= hip - 3);
    const knee = maxOf(top, "knee"), shBar = minOf(top, "sh_bar");
    ctx.last_metrics = { quadril_alto: hip, joelho_alto: knee, ombro_barra: shBar };
    if (hip < this.LOCK || knee < this.LOCK) f.push(NO("No rep: estenda quadril e joelhos por completo no alto", "cf_extensao"));
    if (shBar > 0.05) f.push(NO("No rep: no alto, ombros atrás da barra", "cf_ombros"));
    return f;
  }
}
cfg(CFDeadlift, { ...CF_BASE, key: "cf_deadlift", name: "Deadlift", enter: 145, exit: 152, countMax: 125, minDur: 0.3, closeDelay: 1.0, LOCK: 165 });

// chão
class CFBurpee extends CFExercise {
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_HIP, P.L_ANKLE], [P.R_SHOULDER, P.R_HIP, P.R_ANKLE]); }
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose));
    const m = cfCommon(pose);
    m.body = angleFromVertical(s.sh, s.ank);
    const floor = Math.max(s.ank[1], s.toe[1], s.wr[1]);
    m.hip_floor = (floor - s.hip[1]) / m.torso;
    m.chest_floor = (floor - s.sh[1]) / m.torso;
    return m;
  }
  signal(m) { return 90 - m.body; }
  score(frames, ctx) {
    const f = [];
    const low = firstMin(frames, "s");
    ctx.last_metrics = { quadril_chao: low.hip_floor, peito_chao: low.chest_floor };
    const down = frames.filter(fr => fr.s <= low.s + 10);
    if (!down.some(fr => fr.hip_floor <= this.FLOOR && fr.chest_floor <= this.FLOOR)) f.push(NO("No rep: peito e coxas têm que encostar no chão", "cf_chao"));
    if (!frames.some(fr => extended(fr) && fr.over_l > 0.5 && fr.over_r > 0.5)) f.push(NO("No rep: termine em pé, quadril estendido, com as mãos acima da cabeça", "cf_extensao"));
    return f;
  }
}
cfg(CFBurpee, { key: "cf_burpee", name: "Burpee", camera: "lado", sideView: true, enter: 60, exit: 75, countMax: 25, minDur: 0.6, closeDelay: 0.8, FLOOR: 0.35 });
class CFHandReleasePushUp extends CFExercise {
  constructor() { super(); this.floorY = null; }
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_ELBOW, P.L_WRIST, P.L_HIP, P.L_ANKLE], [P.R_SHOULDER, P.R_ELBOW, P.R_WRIST, P.R_HIP, P.R_ANKLE]); }
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose));
    const elbow = angle(s.sh, s.el, s.wr), body = angleFromVertical(s.sh, s.ank);
    if (elbow >= this.LOCK && body > 50) this.floorY = this.floorY == null ? s.wr[1] : 0.9 * this.floorY + 0.1 * s.wr[1];
    const floor = this.floorY != null ? this.floorY : s.wr[1];
    const arm = Math.max(dist(s.sh, s.el), 1e-6), torso = Math.max(dist(s.sh, s.hip), 1e-6);
    return { elbow, body, line: angle(s.sh, s.hip, s.ank), chest: (floor - s.sh[1]) / torso, release: (floor - s.wr[1]) / arm };
  }
  signal(m) { return m.body > 50 ? m.chest : 2.0; }
  score(frames, ctx) {
    const f = [];
    const chest = minOf(frames, "chest"), release = maxOf(frames, "release");
    ctx.last_metrics = { peito: chest, soltou: release };
    if (chest > 0.30) f.push(NO("No rep: o peito tem que encostar no chão", "cf_peito"));
    if (release < 0.15) f.push(NO("No rep: tire as duas mãos do chão embaixo", "cf_maos"));
    if (maxOf(frames, "elbow") < this.LOCK) f.push(NO("No rep: comece e termine com os cotovelos travados", "cf_lockout"));
    const lines = frames.filter(fr => fr.elbow > 120).map(fr => fr.line);
    if (percentile(lines.length ? lines : [180], 10) < this.LINE) f.push(NO("No rep: corpo reto na subida (sem 'minhoca' e sem subir de joelho)", "cf_linha"));
    return f;
  }
}
cfg(CFHandReleasePushUp, { key: "cf_hrpu", name: "Hand-release push-up", camera: "lado", sideView: true, enter: 0.85, exit: 0.92, countMax: 0.80, minDur: 0.5, closeDelay: 0.4, LOCK: 158, LINE: 155 });
class CFSitUp extends CFExercise {
  constructor() { super(); this.handsDown = false; }
  visible(pose) { return this.visibleIdx(pose, [P.L_SHOULDER, P.L_HIP, P.L_WRIST, P.L_ANKLE], [P.R_SHOULDER, P.R_HIP, P.R_WRIST, P.R_ANKLE]); }
  metrics(pose) {
    const s = sidePts(pose, this.chooseSide(pose));
    const torso = Math.max(dist(s.sh, s.hip), 1e-6);
    const lean = angleFromVertical(s.sh, s.hip);
    const reach = dist(s.wr, s.toe) / torso;
    const behind = (dist(s.wr, s.toe) - dist(s.sh, s.toe)) / torso;
    if (lean >= 75 && behind > 0.3) this.handsDown = true;
    return { lean, reach, behind };
  }
  signal(m) { return m.lean; }
  score(frames, ctx) {
    const f = [];
    const reach = minOf(frames, "reach");
    ctx.last_metrics = { mao_pe: reach, tronco_min: minOf(frames, "s") };
    const hands = this.handsDown; this.handsDown = false;
    if (reach > 0.5) f.push(NO("No rep: as mãos têm que tocar os pés", "cf_pes"));
    if (!hands) f.push(NO("No rep: deite e toque o chão acima da cabeça antes de subir", "cf_deitar"));
    return f;
  }
}
cfg(CFSitUp, { key: "cf_situp", name: "Sit-up abmat", camera: "lado", sideView: true, enter: 70, exit: 80, countMax: 45, minDur: 0.5 });

// barra
class Bar extends CFExercise {
  metrics(pose) {
    const p = i => pose.xy[i];
    const m = cfCommon(pose), torso = m.torso;
    const bar = (p(P.L_WRIST)[1] + p(P.R_WRIST)[1]) / 2;
    m.elbow = (m.elbow_l + m.elbow_r) / 2;
    m.chin = (chinY(pose) - bar) / torso;
    m.chest = ((p(P.L_SHOULDER)[1] + p(P.R_SHOULDER)[1]) / 2 - bar) / torso;
    m.toes = (Math.max(p(P.L_FOOT)[1], p(P.R_FOOT)[1]) - bar) / torso;
    m.k2e = Math.max(dist(p(P.L_KNEE), p(P.L_ELBOW)), dist(p(P.R_KNEE), p(P.R_ELBOW))) / torso;
    m.knee_hip = ((p(P.L_KNEE)[1] + p(P.R_KNEE)[1]) - (p(P.L_HIP)[1] + p(P.R_HIP)[1])) / 2 / torso;
    const sh = mid(p(P.L_SHOULDER), p(P.R_SHOULDER)), hp = mid(p(P.L_HIP), p(P.R_HIP)), an = mid(p(P.L_ANKLE), p(P.R_ANKLE));
    m.pike = angle(sh, hp, an);
    m.hipk = angle(sh, hp, mid(p(P.L_KNEE), p(P.R_KNEE)));
    return m;
  }
}
cfg(Bar, { camera: "frente ou lado", required: [P.L_SHOULDER, P.R_SHOULDER, P.L_ELBOW, P.R_ELBOW, P.L_WRIST, P.R_WRIST], HANG: 160 });
class CFPullUp extends Bar {
  signal(m) { return m.elbow; }
  score(frames, ctx) {
    const f = [];
    const chin = minOf(frames, "chin"), pre = ctx.pre_max ?? 180;
    ctx.last_metrics = { queixo: chin, braco_inicio: pre };
    if (pre < this.HANG) f.push(NO("No rep: comece com os braços totalmente estendidos", "cf_estender"));
    if (chin > 0) f.push(NO("No rep: o queixo não passou a barra", "cf_queixo"));
    return f;
  }
}
cfg(CFPullUp, { key: "cf_pullup", name: "Pull-up (queixo na barra)", enter: 140, exit: 150, countMax: 115, minDur: 0.5 });
class CFChestToBar extends CFPullUp {
  score(frames, ctx) {
    const f = super.score(frames, ctx).filter(x => x.code !== "cf_queixo");
    const chest = minOf(frames, "chest");
    ctx.last_metrics.peito = chest;
    if (chest > this.CHEST) f.push(NO("No rep: o peito não chegou na barra", "cf_peito"));
    return f;
  }
}
cfg(CFChestToBar, { key: "cf_c2b", name: "Chest-to-bar", CHEST: 0.02 });
class CFToesToBar extends Bar {
  signal(m) { return m.pike; }
  score(frames, ctx) {
    const toes = minOf(frames, "toes");
    ctx.last_metrics = { pes_barra: toes };
    return toes > this.TOES ? [NO("No rep: os dois pés têm que tocar a barra ao mesmo tempo", "cf_pes")] : [];
  }
}
cfg(CFToesToBar, { key: "cf_t2b", name: "Toes-to-bar", enter: 150, exit: 160, countMax: 120, minDur: 0.4, TOES: 0.10 });
class CFKneesToElbows extends CFToesToBar {
  signal(m) { return m.hipk; }
  score(frames, ctx) {
    const k = minOf(frames, "k2e");
    ctx.last_metrics = { joelho_cotovelo: k };
    return k > this.K2E ? [NO("No rep: os joelhos têm que encostar nos cotovelos", "cf_joelhos")] : [];
  }
}
cfg(CFKneesToElbows, { key: "cf_k2e", name: "Knees-to-elbows", K2E: 0.50 });
class CFKneeRaise extends CFKneesToElbows {
  score(frames, ctx) {
    const k = minOf(frames, "knee_hip");
    ctx.last_metrics = { joelho_quadril: k };
    return k > 0 ? [NO("No rep: os joelhos têm que passar acima do quadril", "cf_joelhos")] : [];
  }
}
cfg(CFKneeRaise, { key: "cf_knee_raise", name: "Hanging knee raise", enter: 155, exit: 165, countMax: 140 });

// unilaterais
class CFLunge extends CFExercise {
  metrics(pose) {
    const p = i => pose.xy[i];
    const m = cfCommon(pose);
    const lk = angle(p(P.L_HIP), p(P.L_KNEE), p(P.L_ANKLE)), rk = angle(p(P.R_HIP), p(P.R_KNEE), p(P.R_ANKLE));
    const floor = Math.max(p(P.L_FOOT)[1], p(P.R_FOOT)[1], p(P.L_ANKLE)[1], p(P.R_ANKLE)[1]);
    const shin = Math.max((dist(p(P.L_KNEE), p(P.L_ANKLE)) + dist(p(P.R_KNEE), p(P.R_ANKLE))) / 2, 1e-6);
    const lowKnee = Math.max(p(P.L_KNEE)[1], p(P.R_KNEE)[1]);
    return Object.assign(m, { knee_min: Math.min(lk, rk), knee_max: Math.max(lk, rk), knee_floor: (floor - lowKnee) / shin });
  }
  signal(m) { return m.knee_min; }
  score(frames, ctx) {
    const f = [];
    const kf = minOf(frames, "knee_floor");
    const top = Math.max(...frames.map(fr => Math.min(fr.knee_min, fr.knee_max)));
    ctx.last_metrics = { joelho_chao: kf, joelhos_alto: top };
    if (kf > this.KNEE_FLOOR) f.push(NO("No rep: o joelho de trás tem que tocar o chão", "cf_joelho_chao"));
    if (top < 160 || !frames.some(fr => extended(fr, 160))) f.push(NO("No rep: fique em pé, quadril e joelhos estendidos", "cf_extensao"));
    return f;
  }
}
cfg(CFLunge, { key: "cf_lunge", name: "Lunge", camera: "lado", required: [P.L_HIP, P.R_HIP, P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE],
  enter: 150, exit: 160, countMax: 125, minDur: 0.5, closeDelay: 0.5, KNEE_FLOOR: 0.30 });
class CFPistol extends CFExercise {
  metrics(pose) {
    const p = i => pose.xy[i];
    const m = cfCommon(pose);
    const left = p(P.L_ANKLE)[1] >= p(P.R_ANKLE)[1];
    const [hip, knee, ank, other] = left ? [P.L_HIP, P.L_KNEE, P.L_ANKLE, P.R_ANKLE] : [P.R_HIP, P.R_KNEE, P.R_ANKLE, P.L_ANKLE];
    const shin = Math.max(dist(p(knee), p(ank)), 1e-6);
    return Object.assign(m, { work: angle(p(hip), p(knee), p(ank)), hip_knee: (p(hip)[1] - p(knee)[1]) / shin, free: (p(ank)[1] - p(other)[1]) / shin });
  }
  signal(m) { return m.work; }
  score(frames, ctx) {
    const f = [];
    const depth = maxOf(frames, "hip_knee");
    const free = minOf(bottom(frames), "free");
    ctx.last_metrics = { quadril_joelho: depth, pe_livre: free };
    if (depth < -0.05) f.push(NO("No rep: o quadril tem que passar abaixo do joelho", "cf_profundidade"));
    if (free < 0.10) f.push(NO("No rep: o pé livre não pode tocar o chão", "cf_pe_livre"));
    if (!frames.some(fr => fr.work >= 165 && fr.lean <= 30)) f.push(NO("No rep: termine em pé, com quadril e joelho estendidos", "cf_extensao"));
    return f;
  }
}
cfg(CFPistol, { key: "cf_pistol", name: "Pistol", camera: "lado ou frente", required: [P.L_HIP, P.R_HIP, P.L_KNEE, P.R_KNEE, P.L_ANKLE, P.R_ANKLE],
  enter: 145, exit: 158, countMax: 110, minDur: 0.6, closeDelay: 0.4 });

export const CROSSFIT = [
  CFSquat, CFFrontSquat, CFOverheadSquat, CFThruster, CFWallBall, CFShoulderToOverhead, CFKettlebellSwing,
  CFDumbbellSnatch, CFClean, CFDeadlift, CFBurpee, CFHandReleasePushUp, CFSitUp, CFPullUp, CFChestToBar,
  CFToesToBar, CFKneesToElbows, CFKneeRaise, CFLunge, CFPistol,
].map(c => c.prototype.key);

export const EXERCISES = Object.fromEntries([
  Agachamento, Terra, Stiff, Rosca, Afundo, Prancha, Flexao, Desenvolvimento, ElevacaoLateral, Remada,
  BarraFixa, Paralela, KettlebellSwing, Hiperextensao, AfundoBulgaro, Zercher, RoscaMartelo, RoscaScott,
  PendlayRow, GorillaRow, DesenvolvimentoBarra,
  CFSquat, CFFrontSquat, CFOverheadSquat, CFThruster, CFWallBall, CFShoulderToOverhead, CFKettlebellSwing,
  CFDumbbellSnatch, CFClean, CFDeadlift, CFBurpee, CFHandReleasePushUp, CFSitUp, CFPullUp, CFChestToBar,
  CFToesToBar, CFKneesToElbows, CFKneeRaise, CFLunge, CFPistol,
].map(c => [c.prototype.key, c]));
export const make = key => new EXERCISES[key]();

// ---------------------------------------------------------------- sessão (máquina de estados)
export class Session {
  constructor(ex) {
    this.ex = ex; this.state = "inicio"; this.reps = []; this.ignored = [];
    this.s = null; this.frames = []; this.tStart = 0; this.min = Infinity; this.cue = new Cue();
    this.lostSince = null; this.ctx = {}; this.preMax = -Infinity; this.exitT = 0;
    this.win = []; this.winStart = null;
  }
  get average() { return this.reps.length ? mean(this.reps.map(r => r.score)) : null; }
  get inRep() { return this.state === "rep" || this.state === "fechando"; }

  update(pose, t) {
    const ex = this.ex;
    const res = (visible, phase, signal, liveCue, metrics, newRep = null, ignored = null) =>
      ({ t, visible, phase, signal, reps: this.reps.length, liveCue, metrics, newRep, ignored, side: ex.side });
    if (!pose || !ex.visible(pose)) {
      if (this.lostSince == null) this.lostSince = t;
      if (this.state === "rep" && t - this.lostSince > 1.5) { this.state = "pronto"; this.frames = []; }
      return res(false, "fora", NaN, null, {});
    }
    this.lostSince = null;
    if (!("t0" in this.ctx)) this.ctx.t0 = t;
    if (ex.sideView) ex.chooseSide(pose);
    let m = ex.metrics(pose);
    const raw = ex.signal(m);
    if (!Number.isFinite(raw)) return res(false, "fora", NaN, null, m);
    this.s = this.s == null ? raw : ex.smooth * this.s + (1 - ex.smooth) * raw;
    const s = this.s;
    m = { ...m, t, s };
    if (ex.timed) return this.updateTimed(m, t);

    let newRep = null, ignored = null, phase = "pronto";
    if (this.state === "inicio") {
      this.state = s < ex.enter ? "rep" : "pronto";
      this.tStart = t; this.min = s; this.frames = [];
    }
    if (this.state === "pronto") {
      phase = "pronto";
      this.preMax = Math.max(this.preMax, s);
      if (s < ex.enter) {
        this.ctx.pre_max = this.preMax; this.preMax = -Infinity;
        this.state = "rep"; this.tStart = t; this.min = s; this.frames = [];
      }
    }
    if (this.state === "rep") {
      this.frames.push(m);
      this.min = Math.min(this.min, s);
      const n = this.frames.length;
      phase = s <= this.min + 1e-9 && s < ex.countMax ? "embaixo"
        : (n < 2 || s <= this.frames[n - 2].s ? "descendo" : "subindo");
      if (s > ex.exit) {
        if (ex.closeDelay > 0) { this.state = "fechando"; this.exitT = t; phase = "no alto"; }
        else { [newRep, ignored] = this.closeRep(t); this.state = "pronto"; phase = "pronto"; }
      } else if (t - this.tStart > ex.maxDur) { this.state = "pronto"; this.frames = []; phase = "pronto"; }
    } else if (this.state === "fechando") {
      phase = "no alto";
      if (s > ex.exit) this.frames.push(m);
      if (t - this.exitT >= ex.closeDelay || s < ex.exit - 5) {
        [newRep, ignored] = this.closeRep(t);
        this.state = "pronto"; phase = "pronto";
        if (s < ex.enter) { this.state = "rep"; this.tStart = t; this.min = s; this.frames = [m]; }
      }
    }
    const cue = this.cue.update(t, this.state === "rep" ? ex.liveCheck(m, phase) : null);
    return res(true, phase, s, cue, m, newRep, ignored);
  }

  closeRep(t) {
    const ex = this.ex, frames = this.frames;
    this.frames = [];
    const dur = t - this.tStart;
    let reason;
    if (this.min > ex.countMax) reason = ex.ignoreLabel;
    else if (dur < ex.minDur) reason = "Movimento rápido demais para ser uma repetição";
    else reason = ex.accept(frames, this.ctx);
    if (reason) {
      const r = { index: this.ignored.length + 1, tStart: this.tStart, tEnd: t, score: NaN, faults: [], metrics: {}, counted: false, ignoredReason: reason };
      this.ignored.push(r);
      return [null, r];
    }
    const faults = ex.score(frames, this.ctx);
    const score = Math.max(0, 10 - faults.reduce((a, f) => a + f.penalty, 0));
    const rep = { index: this.reps.length + 1, tStart: this.tStart, tEnd: t, score, faults, metrics: { ...(this.ctx.last_metrics || {}) }, counted: true, minSignal: this.min };
    this.reps.push(rep);
    return [rep, null];
  }

  updateTimed(m, t) {
    const ex = this.ex;
    const [ok, cueMsg] = ex.frameOk(m);
    const holding = ex.holding(m);
    let newRep = null;
    if (holding) {
      if (this.winStart == null) { this.winStart = t; this.win = []; }
      this.win.push([t, ok, cueMsg]);
      if (t - this.winStart >= ex.windowS) newRep = this.closeWindow(t);
    } else {
      if (this.winStart != null && t - this.winStart >= 2.0) newRep = this.closeWindow(t);
      this.winStart = null; this.win = [];
    }
    const cue = this.cue.update(t, holding ? cueMsg : null);
    return { t, visible: true, phase: holding ? "segurando" : "pronto", signal: m.s, reps: this.reps.length, liveCue: cue, metrics: m, newRep, ignored: null, side: ex.side };
  }

  closeWindow(t) {
    const ex = this.ex;
    const frac = this.win.length ? mean(this.win.map(w => (w[1] ? 1 : 0))) : 0;
    const faults = ex.windowFaults(this.win, frac);
    const rep = { index: this.reps.length + 1, tStart: this.winStart, tEnd: t, score: Math.round(100 * frac) / 10, faults, metrics: { alinhado: frac }, counted: true };
    this.reps.push(rep);
    this.winStart = t; this.win = [];
    return rep;
  }
}

// ---------------------------------------------------------------- critérios do painel
const crit = (label, codes, live = null) => ({ label, codes, live });
const L = {
  feet: (m, ex, inRep) => (!inRep || m.s > 0.6 ? null : ex.FEET[0] <= m.feet_ratio && m.feet_ratio <= ex.FEET[1]),
  knees: (m, ex, inRep) => (!inRep || m.s > 0.75 ? null : m.knee_ratio >= ex.VALGUS),
  depth: (m, ex, inRep, repMin) => (!inRep ? null : repMin <= ex.DEPTH_OK ? true : null),
  hingeKneeToe: (m, ex, inRep) => (!inRep ? null : m.knee_toe <= ex.KNEE_TOE),
  curlLean: (m, ex, inRep) => (!inRep || ex.lean0 == null ? null : m.lean - ex.lean0 <= ex.LEAN),
  curlElbow: (m, ex, inRep) => (!inRep ? null : m.drift <= ex.ELBOW_DRIFT),
  plank: (m, ex) => ex.LOW <= m.hip_off && m.hip_off <= ex.HIGH,
  line: (m, ex, inRep) => (!inRep ? null : m.line >= ex.LINE),
  torsoLunge: (m, ex, inRep) => (!inRep ? null : m.torso <= ex.TORSO),
};
export const CRITERIA = {
  agachamento: [crit("Pés e ombros", ["pes"], L.feet), crit("Joelho e tornozelo", ["valgo"], L.knees), crit("Profundidade", ["raso", "quase"], L.depth)],
  terra: [crit("Coluna", ["coluna"]), crit("Joelho e ponta do pé", ["joelho_pe"], L.hingeKneeToe), crit("Travamento", ["travamento"])],
  stiff: [crit("Joelhos", ["joelho"]), crit("Amplitude", ["amplitude"]), crit("Travamento", ["travamento"])],
  rosca: [crit("Amplitude", ["amplitude"]), crit("Cotovelo", ["cotovelo"], L.curlElbow), crit("Tronco", ["balanco"], L.curlLean)],
  rosca_scott: [crit("Amplitude em cima", ["amplitude"]), crit("Extensão embaixo", ["extensao"])],
  afundo: [crit("Profundidade", ["raso"]), crit("Joelho e ponta do pé", ["joelho_pe"]), crit("Tronco", ["tronco"], L.torsoLunge)],
  bulgaro: [crit("Profundidade", ["raso"]), crit("Tronco", ["tronco"], L.torsoLunge)],
  prancha: [crit("Quadril alinhado", ["linha"], L.plank)],
  flexao: [crit("Profundidade", ["raso"]), crit("Corpo alinhado", ["linha"], L.line)],
  desenvolvimento: [crit("Braços estendidos", ["travamento"]), crit("Simetria", ["assimetria"])],
  elevacao_lateral: [crit("Altura", ["amplitude", "alto"]), crit("Simetria", ["assimetria"])],
  remada: [crit("Amplitude", ["amplitude"]), crit("Tronco inclinado", ["tronco"]), crit("Tronco firme", ["balanco"])],
  barra_fixa: [crit("Queixo na barra", ["queixo"]), crit("Braço estendido", ["extensao"]), crit("Sem balanço", ["kipping"])],
  paralela: [crit("Profundidade", ["raso", "fundo"]), crit("Extensão", ["travamento"])],
  kb_swing: [crit("Dobra no quadril", ["agachou"]), crit("Quadril estendido", ["travamento"]), crit("Tronco no alto", ["tronco"])],
  hiperextensao: [crit("Amplitude", ["amplitude"]), crit("Lombar no topo", ["hiper"])],
};
// CrossFit: um critério por padrão de movimento do juiz (verde = todas as reps passaram nesse ponto)
const CF_DEPTH = crit("Quadril abaixo do joelho", ["cf_profundidade"]);
const CF_EXT = crit("Extensão completa", ["cf_extensao"]);
const CF_LOCK = crit("Braços travados no alto", ["cf_lockout"]);
Object.assign(CRITERIA, {
  cf_air_squat: [CF_DEPTH, CF_EXT],
  cf_front_squat: [CF_DEPTH, CF_EXT],
  cf_overhead_squat: [CF_DEPTH, CF_EXT, crit("Barra travada o tempo todo", ["cf_lockout"])],
  cf_thruster: [CF_DEPTH, crit("Travado acima da cabeça", ["cf_lockout"])],
  cf_wall_ball: [CF_DEPTH, crit("Lançamento", ["cf_lancamento"])],
  cf_s2oh: [crit("Travado com pernas estendidas", ["cf_lockout"])],
  cf_kb_swing: [crit("Acima da cabeça", ["cf_lockout"]), CF_EXT],
  cf_db_snatch: [crit("Tocou o chão", ["cf_chao"]), CF_LOCK, crit("Alternou o braço", ["cf_alternar"])],
  cf_clean: [crit("Saiu do chão", ["cf_chao"]), crit("Em pé com a barra no ombro", ["cf_extensao"])],
  cf_deadlift: [CF_EXT, crit("Ombros atrás da barra", ["cf_ombros"])],
  cf_burpee: [crit("Peito e coxas no chão", ["cf_chao"]), crit("Em pé, mãos acima da cabeça", ["cf_extensao"])],
  cf_hrpu: [crit("Peito no chão", ["cf_peito"]), crit("Soltou as mãos", ["cf_maos"]), crit("Cotovelos travados", ["cf_lockout"]), crit("Corpo reto", ["cf_linha"])],
  cf_situp: [crit("Mãos no chão atrás", ["cf_deitar"]), crit("Mãos nos pés", ["cf_pes"])],
  cf_pullup: [crit("Braços estendidos embaixo", ["cf_estender"]), crit("Queixo acima da barra", ["cf_queixo"])],
  cf_c2b: [crit("Braços estendidos embaixo", ["cf_estender"]), crit("Peito na barra", ["cf_peito"])],
  cf_t2b: [crit("Pés na barra", ["cf_pes"])],
  cf_k2e: [crit("Joelhos nos cotovelos", ["cf_joelhos"])],
  cf_knee_raise: [crit("Joelhos acima do quadril", ["cf_joelhos"])],
  cf_lunge: [crit("Joelho de trás no chão", ["cf_joelho_chao"]), CF_EXT],
  cf_pistol: [CF_DEPTH, crit("Pé livre sem tocar", ["cf_pe_livre"]), CF_EXT],
});
for (const [k, base] of [["zercher", "agachamento"], ["rosca_martelo", "rosca"], ["pendlay", "remada"], ["gorilla_row", "remada"], ["desenvolvimento_barra", "desenvolvimento"]])
  CRITERIA[k] = CRITERIA[base];

export function criteriaState(key, ex, metrics, inRep, repMin, reps) {
  return (CRITERIA[key] || []).map(c => {
    const okCounts = reps.map(r => !r.faults.some(f => c.codes.includes(f.code)));
    const score = okCounts.length ? 10 * okCounts.filter(Boolean).length / okCounts.length : null;
    let live = null;
    if (c.live && metrics && Object.keys(metrics).length) {
      try { live = c.live(metrics, ex, inRep, repMin); if (live !== null && typeof live !== "boolean") live = null; } catch { live = null; }
    }
    let status;
    if (live !== null) status = live ? "verde" : "vermelho";
    else if (inRep) status = "cinza";
    else if (reps.length) status = okCounts[okCounts.length - 1] ? "verde" : "vermelho";
    else status = "cinza";
    return { label: c.label, status, score };
  });
}

// ---------------------------------------------------------------- reconhecer o exercício sozinho
// Olha os últimos segundos de movimento e decide pela "assinatura": o que se move (joelho, quadril,
// cotovelo, braço), a postura (em pé, deitado, tronco inclinado) e a posição de pés e mãos.
// Regras simples e explicáveis; as variações (zercher, martelo, Scott, pendlay...) escolhe-se à mão.
function genericFeatures(pose) {
  const p = i => pose.xy[i];
  const sh = mid(p(P.L_SHOULDER), p(P.R_SHOULDER)), hp = mid(p(P.L_HIP), p(P.R_HIP));
  const an = mid(p(P.L_ANKLE), p(P.R_ANKLE));
  const torso = Math.max(dist(sh, hp), 1e-6);
  const shin = Math.max((dist(p(P.L_KNEE), p(P.L_ANKLE)) + dist(p(P.R_KNEE), p(P.R_ANKLE))) / 2, 1e-6);
  const avg = (a, b) => (a + b) / 2;
  const wristY = avg(p(P.L_WRIST)[1], p(P.R_WRIST)[1]);
  return {
    body: angleFromVertical(sh, an),                                  // ~90 = deitado
    lean: angleFromVertical(sh, hp),                                  // inclinação do tronco
    width: Math.abs(p(P.L_SHOULDER)[0] - p(P.R_SHOULDER)[0]) / torso, // de frente ~0.6+, de lado ~0.2
    knee: avg(angle(p(P.L_HIP), p(P.L_KNEE), p(P.L_ANKLE)), angle(p(P.R_HIP), p(P.R_KNEE), p(P.R_ANKLE))),
    hip: avg(angle(p(P.L_SHOULDER), p(P.L_HIP), p(P.L_KNEE)), angle(p(P.R_SHOULDER), p(P.R_HIP), p(P.R_KNEE))),
    elbow: Math.min(angle(p(P.L_SHOULDER), p(P.L_ELBOW), p(P.L_WRIST)), angle(p(P.R_SHOULDER), p(P.R_ELBOW), p(P.R_WRIST))),
    abd: avg(angle(p(P.L_HIP), p(P.L_SHOULDER), p(P.L_ELBOW)), angle(p(P.R_HIP), p(P.R_SHOULDER), p(P.R_ELBOW))),
    wrist: (wristY - sh[1]) / torso,                                  // < 0 = mãos acima do ombro
    wristHip: (wristY - hp[1]) / torso,                               // > 0 = mãos abaixo do quadril
    overhead: wristY < p(P.NOSE)[1] ? 1 : 0,
    shY: sh[1] / torso, wy: wristY / torso,                                               // sobe e desce do ombro (barra, paralela)
    splitX: Math.abs(p(P.L_ANKLE)[0] - p(P.R_ANKLE)[0]) / shin,
    splitY: Math.abs(p(P.L_ANKLE)[1] - p(P.R_ANKLE)[1]) / shin,
    hipY: hp[1] / torso,
    torsoLen: torso, shinLen: shin, hipX: hp[0],
    lax: p(P.L_ANKLE)[0], lay: p(P.L_ANKLE)[1], rax: p(P.R_ANKLE)[0], ray: p(P.R_ANKLE)[1],
    // perna mais visível (de lado, a de trás fica escondida)
    legsVis: Math.max(Math.min(pose.vis[P.L_KNEE], pose.vis[P.L_ANKLE]), Math.min(pose.vis[P.R_KNEE], pose.vis[P.R_ANKLE])),
  };
}

export class Detector {
  constructor(windowS = 3.5) { this.windowS = windowS; this.buf = []; this.last = null; this.streak = 0; this.why = ""; }
  push(pose, t) {
    if (pose) this.buf.push({ t, f: genericFeatures(pose) });
    while (this.buf.length && t - this.buf[0].t > this.windowS) this.buf.shift();
  }
  reset() { this.buf = []; this.last = null; this.streak = 0; }
  // devolve {key, why} quando tem certeza (mesma resposta 2 vezes seguidas), senão null
  decide() {
    const r = this.classify();
    if (r && r.key === this.last) this.streak += 1; else { this.last = r ? r.key : null; this.streak = r ? 1 : 0; }
    this.why = r ? r.why : "";
    return r && this.streak >= 2 ? r : null;
  }
  classify() {
    const b = this.buf;
    if (b.length < 15 || b[b.length - 1].t - b[0].t < 1.5) return null;
    const col = k => b.map(x => x.f[k]).filter(Number.isFinite);
    const rng = k => percentile(col(k), 95) - percentile(col(k), 5);
    const med = k => percentile(col(k), 50);
    const lo = k => percentile(col(k), 5), hi = k => percentile(col(k), 95);
    const R_ = v => percentile(v, 95) - percentile(v, 5);
    const R = { lax: rng("lax"), lay: rng("lay"), rax: rng("rax"), ray: rng("ray"), knee: rng("knee"), hip: rng("hip"), elbow: rng("elbow"), abd: rng("abd"), wrist: rng("wrist"), shY: rng("shY"), hipY: rng("hipY"), lean: rng("lean") };
    const side = med("width") < 0.45;
    // andando, chegando perto da câmera ou ponto do corpo pulando: não dá para dizer nada
    // pés saindo do lugar = andando (exceto deitado/pendurado, em que os pés não apoiam)
    if (med("body") < 55 && med("overhead") < 0.8 && Math.min(Math.max(R.lax, R.lay), Math.max(R.rax, R.ray)) / med("shinLen") > 0.6) return null;
    if ((hi("hipX") - lo("hipX")) / med("torsoLen") > 0.8) return null;
    if (hi("lean") > 120 && med("body") < 55) return null;
    const legs = med("legsVis") > 0.5;

    // deitado: prancha ou flexão
    if (med("body") > 55 && legs) {
      if (R.elbow > 30 && hi("elbow") > 140) return { key: "flexao", why: "corpo deitado e cotovelo dobrando" };
      if (R.hipY < 0.25) return { key: "prancha", why: "corpo deitado e parado" };
      return null;
    }
    // mãos acima da cabeça o tempo todo e o corpo subindo: barra fixa
    if (med("overhead") > 0.8 && R.elbow > 40 && R.shY > 0.25) return { key: "barra_fixa", why: "mãos acima da cabeça e o corpo subindo" };
    // mãos indo do ombro para cima da cabeça: desenvolvimento
    if (R.wrist > 0.45 && lo("wrist") < -0.55 && hi("wrist") > -0.55 && R.knee < 25 && R.hip < 25) return { key: "desenvolvimento", why: "mãos subindo do ombro para cima da cabeça" };
    // braços abrindo para o lado, cotovelo quase reto: elevação lateral
    if (R.abd > 40 && med("elbow") > 130 && R.knee < 25 && !side) return { key: "elevacao_lateral", why: "braços abrindo para os lados" };

    // cotovelo dobrando muito com as mãos indo do quadril ao ombro: rosca (mesmo roubando com as pernas)
    if (R.elbow > 60 && R.wrist > 0.5 && hi("wrist") > 0.5 && lo("wrist") < 0.3 && med("lean") < 30 && R.shY < 0.5)
      return { key: "rosca", why: "cotovelo dobrando e o peso indo até o ombro" };
    const legsMove = R.knee > 30 || R.hip > 30;
    if (legsMove && legs) {
      // pés um à frente do outro: afundo (ou búlgaro, com o pé de trás mais alto)
      if (med("splitY") > 0.8 && med("splitX") > 0.5 && R.knee > 30) return { key: "bulgaro", why: "um pé mais alto que o outro (no banco)" };
      if (side && med("splitX") > 0.7 && R.knee > 30) return { key: "afundo", why: "pernas afastadas, uma à frente da outra" };
      // dobra de quadril com tronco inclinado e mãos descendo: terra / stiff / swing / remada
      const hinge = hi("lean") > 40 && hi("wristHip") > 0.15;
      if (hinge) {
        if (R.elbow > 45 && R.lean < 15 && med("lean") > 40) return { key: "remada", why: "tronco inclinado parado e cotovelo puxando" };
        if (lo("wrist") < 0.35 && R.wrist > 0.8) return { key: "kb_swing", why: "dobra no quadril e as mãos sobem até o peito" };
        if (lo("knee") < 125) return { key: "terra", why: "dobra no quadril e nos joelhos, mãos até o chão" };
        return { key: "stiff", why: "dobra no quadril com joelhos quase retos" };
      }
      if (R.knee > 35) return { key: "agachamento", why: "joelhos e quadril dobrando com o tronco em pé" };
      return null;
    }
    // tronco inclinado parado e só o cotovelo trabalha: remada
    if (med("lean") > 40 && R.lean < 15 && R.elbow > 45) return { key: "remada", why: "tronco inclinado parado e cotovelo puxando" };
    // em pé, só o cotovelo dobra: rosca; ombro subindo e descendo com mãos abaixo: paralela
    if (R.elbow > 50 && R.shY > 0.3 && R.shY < 1.2 && rng("wy") < 0.4 * R.shY && R.knee < 25 && lo("wrist") > 0.2) return { key: "paralela", why: "corpo subindo e descendo apoiado nas mãos" };
    if (R.elbow > 50 && R.shY < 0.2 && med("lean") < 30 && hi("wrist") > 0.4) return { key: "rosca", why: "só o cotovelo dobrando, tronco parado" };
    return null;
  }
}
