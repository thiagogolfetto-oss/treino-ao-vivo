// Treino ao vivo: câmera -> MediaPipe Pose (no próprio celular) -> motor do gym-form-model -> tela.
// Nada sai do aparelho: o vídeo é processado no navegador.
import { EXERCISES, CROSSFIT, make, Session, Detector, criteriaState, mainTip } from "./engine.js";

const MP_VERSION = "1.3.0";
const LOCAL = new URLSearchParams(location.search).has("local");      // testes: arquivos servidos localmente
const MP_JS = LOCAL ? "./vendor/vision_bundle.mjs" : `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/vision_bundle.mjs`;
const MP_WASM = LOCAL ? "./vendor/wasm" : `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`;
const MODEL = LOCAL ? "./vendor/pose_landmarker_lite.task"
  : "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task";

const $ = id => document.getElementById(id);
const COLORS = { verde: "#ccff00", vermelho: "#ff5500", cinza: "#8e8e93" };
const scoreColor = s => (s >= 8 ? "#ccff00" : s >= 5 ? "#ffb340" : "#ff5500");
const fmt = s => (Math.abs(s - Math.round(s)) < 0.05 ? String(Math.round(s)) : s.toFixed(1).replace(".", ","));
const EDGES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [27, 31], [28, 30], [30, 32], [28, 32]];
// gráfico: rótulo e faixa-alvo (agachamento: coxa paralela)
const GRAPH = { agachamento: ["Profundidade", "DEPTH_OK"], zercher: ["Profundidade", "DEPTH_OK"] };

// ------------------------------------------------------------------ tela inicial
const GROUPS = [
  ["Pernas", ["agachamento", "zercher", "afundo", "bulgaro", "terra", "stiff", "kb_swing", "hiperextensao"]],
  ["Costas e braços", ["remada", "pendlay", "gorilla_row", "barra_fixa", "rosca", "rosca_martelo", "rosca_scott"]],
  ["Ombro, peito e core", ["desenvolvimento", "desenvolvimento_barra", "elevacao_lateral", "paralela", "flexao", "prancha"]],
  ["CrossFit (juiz de competição)", CROSSFIT],
];
// CrossFit: cada repetição é válida ou "no rep", como o juiz do Open; o número de reps é o de válidas
const isJudge = () => !!(app.ex && app.ex.judge);
const valid = r => r.score >= 10;
$("pick").innerHTML = `<option value="auto">Automático (reconhece sozinho)</option>` +
  GROUPS.map(([g, ks]) => `<optgroup label="${g}">${ks.map(k => `<option value="${k}">${EXERCISES[k].prototype.name}</option>`).join("")}</optgroup>`).join("");
// no-rep: motivo sem o prefixo "No rep: "
const noRepWhy = r => { const f = r.faults.filter(x => x.penalty >= 10)[0]; if (!f) return ""; const m = f.message.replace(/^No rep:\s*/, ""); return m.charAt(0).toUpperCase() + m.slice(1); };
const judgeTip = r => (valid(r) ? (r.faults.length ? r.faults[0].message : "Repetição válida") : noRepWhy(r));
let facing = "environment";
for (const b of $("facing").querySelectorAll("button")) b.onclick = () => {
  facing = b.dataset.v;
  $("facing").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
};
try { const v = localStorage.getItem("voice"); if (v != null) $("voice").checked = v === "1"; } catch {}
$("voice").onchange = () => { try { localStorage.setItem("voice", $("voice").checked ? "1" : "0"); } catch {} };
const status = t => { $("status").textContent = t; };

// ------------------------------------------------------------------ MediaPipe
let landmarker = null;
async function loadModel() {
  if (landmarker) return landmarker;
  status("Carregando o modelo de pose (uns 5 MB na primeira vez)…");
  const { FilesetResolver, PoseLandmarker } = await import(MP_JS);
  const files = await FilesetResolver.forVisionTasks(MP_WASM);
  const opts = delegate => ({
    baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: "VIDEO", numPoses: 2,
    minPoseDetectionConfidence: 0.5, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5,
  });
  try { landmarker = await PoseLandmarker.createFromOptions(files, opts("GPU")); }
  catch { landmarker = await PoseLandmarker.createFromOptions(files, opts("CPU")); }
  status("");
  return landmarker;
}

// acompanha a mesma pessoa (a mais próxima de onde estava), como gymform/pose.py
const tracker = { center: null, t: -1e9 };
function pickPose(res, w, h, t) {
  const all = res.landmarks || [];
  if (!all.length) return null;
  const aspect = w / h;
  const center = l => [(l[23].x + l[24].x) / 2 * aspect, (l[23].y + l[24].y) / 2];
  let best = null;
  if (tracker.center && t - tracker.t < 1) {
    const d = all.map(l => { const c = center(l); return Math.hypot(c[0] - tracker.center[0], c[1] - tracker.center[1]); });
    const i = d.indexOf(Math.min(...d));
    if (d[i] < 0.12 + 0.6 * (t - tracker.t)) best = all[i]; else return null;
  }
  if (!best) {
    let area = -1;
    for (const l of all) {
      const xs = l.map(p => p.x), ys = l.map(p => p.y);
      const a = (Math.max(...xs) - Math.min(...xs)) * (Math.max(...ys) - Math.min(...ys));
      if (a > area) { area = a; best = l; }
    }
  }
  tracker.center = center(best); tracker.t = t;
  return { xy: best.map(p => [p.x * aspect, p.y]), vis: best.map(p => p.visibility ?? 1), raw: best };
}

// ------------------------------------------------------------------ estado do treino
const app = {
  mode: "auto", key: null, ex: null, session: null, detector: new Detector(), buffer: [],
  graph: [], lastRepT: -1e9, lastRep: null, repShownUntil: 0, cueGoodUntil: 0, prevCue: null,
  sets: [], t0: null, lastDecide: -1,
};
function startExercise(key, replay = []) {
  app.key = key; app.ex = make(key); app.session = new Session(app.ex);
  app.graph = []; app.lastRep = null; app.repShownUntil = 0; app.lastRepT = -1e9;
  for (const { pose, t } of replay) feed(pose, t, true);    // as reps usadas para reconhecer já contam
  $("exName").textContent = app.ex.name;
  $("exSub").textContent = app.mode === "auto" ? "reconhecido automaticamente" : `câmera de ${app.ex.camera}`;
  renderCrit(); renderChips(); renderNums();
}
function endSet() {
  const s = app.session;
  if (s && s.reps.length) {
    const tips = {};
    for (const r of s.reps) for (const f of r.faults) tips[f.message] = (tips[f.message] || 0) + f.penalty;
    let top = Object.entries(tips).sort((a, b) => b[1] - a[1])[0];
    const judge = isJudge();
    if (judge) {     // motivo de no rep mais comum
      const why = {};
      for (const r of s.reps) if (!valid(r)) why[noRepWhy(r)] = (why[noRepWhy(r)] || 0) + 1;
      const w = Object.entries(why).sort((a, b) => b[1] - a[1])[0];
      top = w ? [`No rep mais comum (${w[1]}x): ${w[0]}`] : null;
    }
    const set = { key: app.key, name: app.ex.name, reps: s.reps.length, avg: s.average, scores: s.reps.map(r => r.score),
      judge, valid: s.reps.filter(valid).length,
      crit: criteriaState(app.key, app.ex, {}, false, Infinity, s.reps), tip: top ? top[0] : "Série limpa: mantenha assim", when: Date.now() };
    app.sets.push(set);
    try { const h = JSON.parse(localStorage.getItem("sets") || "[]"); h.push(set); localStorage.setItem("sets", JSON.stringify(h.slice(-60))); } catch {}
    return set;
  }
  return null;
}
function resetToDetect() {
  app.key = null; app.ex = null; app.session = null; app.detector.reset(); app.buffer = [];
  $("exName").textContent = "Procurando o exercício…"; $("exSub").textContent = "Faça uma ou duas repetições";
  $("crit").innerHTML = ""; $("chips").innerHTML = ""; renderNums();
}

// um quadro: pose (ou null) no tempo t (s)
function feed(pose, t, replaying = false) {
  if (app.mode === "auto") {
    app.detector.push(pose, t);
    app.buffer.push({ pose, t });
    while (app.buffer.length && t - app.buffer[0].t > 6) app.buffer.shift();
    if (!replaying && t - app.lastDecide >= 0.5) {
      app.lastDecide = t;
      const r = app.detector.decide();
      const idle = !app.session || (!app.session.inRep && t - Math.max(app.lastRepT, app.session.ctx.t0 ?? t) > 6);
      if (r && r.key !== app.key && idle) {
        if (app.session) endSet();
        const replay = app.buffer.slice();
        startExercise(r.key, replay);
        $("exSub").textContent = "reconhecido automaticamente";
        return null;
      }
    }
  }
  if (!app.session) return null;
  const res = app.session.update(pose, t);
  if (Number.isFinite(res.signal)) app.graph.push([t, res.signal, app.session.inRep]);
  while (app.graph.length && t - app.graph[0][0] > 10) app.graph.shift();
  if (res.newRep) onRep(res.newRep, t, replaying);
  return res;
}

function onRep(rep, t, replaying) {
  app.lastRep = rep; app.lastRepT = t; app.repShownUntil = performance.now() / 1000 + 3.5;
  renderChips(); renderNums();
  if (!replaying) {
    beep(rep.score);
    if (isJudge()) {     // como o juiz: conta em voz alta só as válidas; no rep vem com o motivo
      const n = app.session.reps.filter(valid).length;
      say(valid(rep) ? String(n) : `No rep. ${noRepWhy(rep)}`, !valid(rep));
    } else {
      const tip = mainTip(rep);
      say(rep.faults.length ? `${rep.index}. ${fmt(rep.score)}. ${tip.split(":")[0]}` : `${rep.index}. ${fmt(rep.score)}`);
    }
  }
}

// ------------------------------------------------------------------ som e voz
let audio = null;
function beep(score) {
  try {
    audio ??= new AudioContext();
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = score >= 8 ? 880 : score >= 5 ? 660 : 440;
    g.gain.setValueAtTime(0.15, audio.currentTime); g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.25);
    o.connect(g).connect(audio.destination); o.start(); o.stop(audio.currentTime + 0.25);
  } catch {}
}
let lastSaid = 0;
function say(text, urgent = false) {
  if (!$("voice").checked || !("speechSynthesis" in window)) return;
  const now = performance.now();
  if (!urgent && now - lastSaid < 900) return;
  lastSaid = now;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text); u.lang = "pt-BR"; u.rate = 1.1;
  speechSynthesis.speak(u);
}

// ------------------------------------------------------------------ desenho
const view = $("view"), ctx = view.getContext("2d");
const gc = $("graph"), gx = gc.getContext("2d");
function fit(c) {
  const r = c.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
  if (c.width !== Math.round(r.width * d) || c.height !== Math.round(r.height * d)) { c.width = Math.round(r.width * d); c.height = Math.round(r.height * d); }
  return d;
}
function drawFrame(src, sw, sh, pose, res, mirror) {
  fit(view);
  const W = view.width, H = view.height;
  const s = Math.min(W / sw, H / sh);      // mostra o quadro inteiro (ninguém fica cortado)
  const dw = sw * s, dh = sh * s, ox = (W - dw) / 2, oy = (H - dh) / 2;
  ctx.save();
  if (mirror) { ctx.translate(W, 0); ctx.scale(-1, 1); }
  ctx.drawImage(src, ox, oy, dw, dh);
  if (pose) {
    const bad = app.session && app.session.inRep && critNow.some(c => c.status === "vermelho");
    const col = bad ? "#ff5500" : "#ccff00";
    const P = i => [ox + pose.raw[i].x * dw, oy + pose.raw[i].y * dh];
    ctx.lineWidth = Math.max(3, W / 200); ctx.strokeStyle = col; ctx.lineCap = "round";
    for (const [a, b] of EDGES) {
      if (pose.vis[a] < 0.4 || pose.vis[b] < 0.4) continue;
      const pa = P(a), pb = P(b);
      ctx.beginPath(); ctx.moveTo(...pa); ctx.lineTo(...pb); ctx.stroke();
    }
    ctx.fillStyle = "#fff";
    for (const i of [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
      if (pose.vis[i] < 0.4) continue;
      const p = P(i); ctx.beginPath(); ctx.arc(p[0], p[1], Math.max(4, W / 160), 0, 7); ctx.fill();
    }
  }
  ctx.restore();
}

let critNow = [];
function renderCrit(res) {
  if (!app.session) return;
  const s = app.session;
  critNow = criteriaState(app.key, app.ex, res ? res.metrics : {}, s.inRep, s.inRep ? s.min : Infinity, s.reps);
  $("crit").innerHTML = critNow.map(c => `<div class="card ${c.status}"><div class="t"><span class="dot"></span>${c.label}</div>` +
    `<div class="s" style="color:${c.score == null ? "#c7c7cf" : scoreColor(c.score)}">${c.score == null ? "–" : fmt(c.score)}</div></div>`).join("");
}
function renderChips() {
  const reps = app.session ? app.session.reps : [];
  $("chips").innerHTML = reps.slice(-14).map(r => isJudge()
    ? `<span class="chip" style="background:${valid(r) ? "#ccff00" : "#ff5500"}">${valid(r) ? "✓" : "✗"}</span>`
    : `<span class="chip" style="background:${scoreColor(r.score)}">${fmt(r.score)}</span>`).join("");
}
function renderNums() {
  const s = app.session;
  if (isJudge()) {
    const v = s.reps.filter(valid).length, no = s.reps.length - v;
    $("reps").textContent = v; $("repsLbl").textContent = "válidas";
    $("avg").textContent = no; $("avgLbl").textContent = "no rep"; $("avg").style.color = no ? "#ff5500" : "";
    return;
  }
  $("repsLbl").textContent = "reps"; $("avgLbl").textContent = "média";
  $("reps").textContent = s ? s.reps.length : 0;
  const a = s ? s.average : null;
  $("avg").textContent = a == null ? "–" : fmt(a);
  $("avg").style.color = a == null ? "" : scoreColor(a);
}
function renderCue(res) {
  const now = performance.now() / 1000;
  const cue = res && res.liveCue;
  if (cue) { $("cue").textContent = "!  " + cue; $("cue").className = ""; if (cue !== app.prevCue) say(cue, true); }
  else if (app.prevCue) { app.cueGoodUntil = now + 0.8; }
  if (!cue) {
    if (now < app.cueGoodUntil) { $("cue").textContent = "✓  Boa!"; $("cue").className = "good"; }
    else $("cue").className = "hidden";
  }
  app.prevCue = cue || null;
}
function renderRepCard() {
  const r = app.lastRep, show = r && performance.now() / 1000 < app.repShownUntil;
  $("repCard").classList.toggle("hidden", !show);
  if (!show) return;
  if (isJudge()) {
    $("repScore").textContent = valid(r) ? "✓" : "✗"; $("repScore").style.background = valid(r) ? "#ccff00" : "#ff5500";
    $("repTitle").textContent = valid(r) ? `Válida (${app.session.reps.filter(valid).length})` : "NO REP";
    $("repTip").textContent = judgeTip(r);
    const more = r.faults.filter(x => x.penalty >= 10).length - 1;
    $("repMore").textContent = more > 0 ? `+${more} motivo${more > 1 ? "s" : ""}` : "";
    return;
  }
  $("repScore").textContent = fmt(r.score); $("repScore").style.background = scoreColor(r.score);
  $("repTitle").textContent = app.ex.timed ? `Bloco ${r.index} (5 s)` : `Repetição ${r.index}`;
  $("repTip").textContent = mainTip(r);
  $("repMore").textContent = r.faults.length > 1 ? `+${r.faults.length - 1} ponto${r.faults.length > 2 ? "s" : ""} a melhorar` : "";
}
function drawGraph(tNow) {
  const d = fit(gc), W = gc.width, H = gc.height;
  gx.clearRect(0, 0, W, H);
  const g = app.graph;
  $("graphLbl").textContent = (GRAPH[app.key] || ["Movimento"])[0];
  if (g.length < 2 || !app.ex) return;
  const ex = app.ex, vals = g.map(x => x[1]);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  for (const v of [ex.enter, ex.exit, ex.countMax]) if (Number.isFinite(v) && v !== 0) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const pad = (hi - lo) * 0.1 || 1; lo -= pad; hi += pad;
  const X = t => ((t - (tNow - 10)) / 10) * W, Y = v => 26 * d + (1 - (v - lo) / (hi - lo)) * (H - 34 * d);
  const band = GRAPH[app.key];
  if (band) {   // faixa "meta" (ex.: coxa paralela)
    const y0 = Y(ex[band[1]]), y1 = Y(lo);
    gx.fillStyle = "rgba(52,199,89,.22)"; gx.fillRect(0, y0, W, y1 - y0);
    gx.fillStyle = "#ccff00"; gx.font = `${11 * d}px Inter,sans-serif`; gx.fillText("meta", W - 36 * d, y1 - 4 * d);
  }
  for (const r of app.session.reps) {     // cada repetição pintada pela nota
    if (r.tEnd < tNow - 10) continue;
    gx.fillStyle = scoreColor(r.score) + "33"; gx.fillRect(X(r.tStart), 20 * d, X(r.tEnd) - X(r.tStart), H);
  }
  gx.strokeStyle = "#fff"; gx.lineWidth = 2 * d; gx.beginPath();
  g.forEach(([t, v], i) => (i ? gx.lineTo(X(t), Y(v)) : gx.moveTo(X(t), Y(v))));
  gx.stroke();
  const [t, v] = g[g.length - 1];
  gx.fillStyle = "#fff"; gx.beginPath(); gx.arc(X(t), Y(v), 4 * d, 0, 7); gx.fill();
}

// ------------------------------------------------------------------ laço principal
let stream = null, running = false, source = null, mirror = false, lastTs = -1;
async function run(src, isCamera) {
  const lm = await loadModel();
  $("start").classList.add("hidden"); $("live").classList.remove("hidden");
  running = true; source = src; mirror = isCamera && facing === "user";
  app.mode = $("pick").value === "auto" ? "auto" : "manual";
  app.t0 = null; tracker.center = null; lastTs = -1;
  if (app.mode === "auto") resetToDetect(); else startExercise($("pick").value);
  try { await navigator.wakeLock?.request("screen"); } catch {}
  const loop = () => {
    if (!running) return;
    const v = source;
    if (v.readyState >= 2 && v.videoWidth) {
      const tMs = isCamera ? performance.now() : v.currentTime * 1000;
      if (tMs > lastTs) {
        lastTs = tMs; app.frames = (app.frames || 0) + 1;
        if (app.t0 == null) app.t0 = tMs;
        const t = (tMs - app.t0) / 1000;
        const out = lm.detectForVideo(v, Math.round(tMs));
        const pose = pickPose(out, v.videoWidth, v.videoHeight, t);
        const res = feed(pose ? { xy: pose.xy, vis: pose.vis } : null, t);
        renderCrit(res); renderCue(res); renderRepCard(); drawGraph(t);
        drawFrame(v, v.videoWidth, v.videoHeight, pose, res, mirror);
        if (!app.session) $("exSub").textContent = pose ? (app.detector.why ? `parece: ${app.detector.why}` : "Faça uma ou duas repetições") : "Não estou vendo você: corpo inteiro na tela";
      }
    }
    if (!isCamera && v.ended) { finish(); return; }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}

async function openCamera() {
  try {
    stream?.getTracks().forEach(t => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: facing, width: { ideal: 1280 }, height: { ideal: 720 } } });
  } catch (e) {
    status("Não consegui abrir a câmera. Libere o acesso à câmera para este site nas permissões do navegador e tente de novo.");
    throw e;
  }
  const v = $("cam"); v.srcObject = stream; await v.play();
  return v;
}

$("go").onclick = async () => {
  try { audio ??= new AudioContext(); } catch {}
  say(" ", true);                       // destrava a voz no iPhone (precisa de um toque)
  try { const v = await openCamera(); await run(v, true); } catch (e) { console.error(e); if (!$("status").textContent) status("Algo deu errado: " + e.message); }
};
$("file").onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const v = $("cam"); v.srcObject = null; v.src = URL.createObjectURL(f); v.muted = true;
  const rate = +new URLSearchParams(location.search).get("rate");   // testes: vídeo mais lento = mais quadros analisados
  if (rate) v.playbackRate = rate;
  await v.play().catch(() => {});
  try { await run(v, false); } catch (err) { status("Algo deu errado: " + err.message); }
};
$("bFlip").onclick = async () => {
  if (!stream) return;
  facing = facing === "user" ? "environment" : "user"; mirror = facing === "user";
  const v = await openCamera(); source = v; tracker.center = null;
};
$("bEnd").onclick = () => finish();
$("bSwitch").onclick = () => showPicker();

function finish() {
  const set = endSet();
  sheet(`<h2>${set ? set.name : "Série encerrada"}</h2>` + (set ? summaryHTML(set) : `<p>Nenhuma repetição contada nesta série.</p>`) +
    `<button class="big" id="sNext">Próxima série</button><button class="big" id="sExit" style="background:#26262e;margin-top:8px">Sair</button>`);
  $("sNext").onclick = () => { closeSheet(); if (app.mode === "auto") resetToDetect(); else startExercise(app.key); if (source && !stream) source.play(); };
  $("sExit").onclick = () => {
    closeSheet(); running = false; stream?.getTracks().forEach(t => t.stop()); stream = null;
    $("live").classList.add("hidden"); $("start").classList.remove("hidden"); renderHistory();
  };
}
function summaryHTML(set) {
  if (set.judge) return `<p style="margin:0;color:#c7c7cf"><b style="color:#ccff00">${set.valid} válida${set.valid === 1 ? "" : "s"}</b> de ${set.reps} tentativas · <b style="color:${set.reps - set.valid ? "#ff5500" : "#c7c7cf"}">${set.reps - set.valid} no rep</b></p>` +
    `<div class="bars">${set.crit.map(c => `<div class="row"><span>${c.label}</span><div class="track"><div class="fill" style="width:${(c.score ?? 0) * 10}%;background:${scoreColor(c.score ?? 0)}"></div></div><b>${c.score == null ? "–" : fmt(c.score)}</b></div>`).join("")}</div>` +
    `<div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:10px">${set.scores.map(s => `<span class="chip" style="background:${s >= 10 ? "#ccff00" : "#ff5500"}">${s >= 10 ? "✓" : "✗"}</span>`).join("")}</div>` +
    `<div class="tipbox"><b>Para a próxima série</b><br>${set.tip}</div>`;
  return `<p style="margin:0;color:#c7c7cf">${set.reps} repetições · média <b style="color:${scoreColor(set.avg)}">${fmt(set.avg)}</b></p>` +
    `<div class="bars">${set.crit.map(c => `<div class="row"><span>${c.label}</span><div class="track"><div class="fill" style="width:${(c.score ?? 0) * 10}%;background:${scoreColor(c.score ?? 0)}"></div></div><b>${c.score == null ? "–" : fmt(c.score)}</b></div>`).join("")}</div>` +
    `<div style="display:flex;flex-wrap:wrap;gap:4px;margin-top:10px">${set.scores.map(s => `<span class="chip" style="background:${scoreColor(s)}">${fmt(s)}</span>`).join("")}</div>` +
    `<div class="tipbox"><b>Para a próxima série</b><br>${set.tip}</div>`;
}
function showPicker() {
  const keys = ["auto", ...GROUPS.flatMap(g => g[1])];
  sheet(`<h2>Trocar exercício</h2><div class="grid">${keys.map(k => `<button data-k="${k}" class="${(k === "auto" ? app.mode === "auto" : app.mode === "manual" && app.key === k) ? "on" : ""}">${k === "auto" ? "Automático" : EXERCISES[k].prototype.name}</button>`).join("")}</div>`);
  for (const b of $("sheet").querySelectorAll("button[data-k]")) b.onclick = () => {
    endSet(); closeSheet();
    if (b.dataset.k === "auto") { app.mode = "auto"; resetToDetect(); } else { app.mode = "manual"; startExercise(b.dataset.k); }
  };
}
function sheet(html) {
  $("sheet").innerHTML = `<div class="sheet-in">${html}</div>`; $("sheet").classList.remove("hidden");
  if (source && !stream) source.pause();
  $("sheet").onclick = e => { if (e.target.id === "sheet") closeSheet(); };
}
function closeSheet() { $("sheet").classList.add("hidden"); if (source && !stream && !source.ended) source.play(); }

function renderHistory() {
  let h = [];
  try { h = JSON.parse(localStorage.getItem("sets") || "[]"); } catch {}
  const today = new Date().toDateString();
  const rows = h.filter(s => new Date(s.when).toDateString() === today).reverse();
  $("history").innerHTML = rows.length ? `<h2>Séries de hoje</h2>` + rows.map(s =>
    s.judge ? `<div class="hrow"><span><b>${s.name}</b><br>${s.tip}</span><span style="text-align:right"><b style="color:#ccff00">${s.valid}</b><br>de ${s.reps}</span></div>`
    : `<div class="hrow"><span><b>${s.name}</b><br>${s.tip}</span><span style="text-align:right"><b style="color:${scoreColor(s.avg)}">${fmt(s.avg)}</b><br>${s.reps} reps</span></div>`).join("") : "";
}
renderHistory();
window.__app = app;    // usado pelos testes automáticos
window.__test = { feed, startExercise, renderCrit, renderRepCard, drawGraph, finish, show: () => { $("start").classList.add("hidden"); $("live").classList.remove("hidden"); } };
