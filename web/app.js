/* Live projector view. Renders only from /api/log. No external requests. */

const N = 12;
const BUDGET = 20;
const SIGMA = 0.2;
const POLL_MS = 500;

const state = {
  records: [],
  logName: "",
  follow: true,
  paused: false,
  stepIndex: -1,
  light: false,
  typedFor: "",
  edgeEls: new Map(),
  prevEdges: new Map(),
};

const svg = document.getElementById("graph");

function positions() {
  const out = [];
  for (let i = 0; i < N; i += 1) {
    const theta = (2 * Math.PI * i) / N;
    out.push({
      x: 400 + Math.cos(theta) * 310,
      y: 400 - Math.sin(theta) * 310,
    });
  }
  return out;
}

const POS = positions();

function nodeIndex(token) {
  if (typeof token === "number" && token >= 0 && token < N) return token;
  const text = String(token || "");
  if (/^g\d+$/.test(text)) {
    const i = Number(text.slice(1));
    return i >= 0 && i < N ? i : null;
  }
  return null;
}

function parsePosterior(raw) {
  if (!raw) return null;
  if (Array.isArray(raw) && raw.length === N && Array.isArray(raw[0]) && raw[0].length === N) {
    return raw;
  }
  return null;
}

function beliefEdges(posterior) {
  const P = parsePosterior(posterior);
  const edges = [];
  if (!P) return edges;
  for (let i = 0; i < N; i += 1) {
    for (let j = 0; j < N; j += 1) {
      if (i === j) continue;
      const row = P[i][j];
      const pNone = Number(row[2]);
      if (pNone > 0.8) continue;
      const pAct = Number(row[0]);
      const pRep = Number(row[1]);
      let sign = 0;
      let mass = pNone;
      if (pAct >= pRep && pAct >= pNone) {
        sign = 1;
        mass = pAct;
      } else if (pRep >= pAct && pRep >= pNone) {
        sign = -1;
        mass = pRep;
      }
      if (!sign) continue;
      edges.push({ i, j, sign, opacity: Math.max(0.08, Math.min(1, mass)) });
    }
  }
  return edges;
}

function gradedEdges(posterior, trueEdges) {
  const P = parsePosterior(posterior);
  const truth = new Map();
  for (const edge of trueEdges || []) {
    truth.set(`${edge[0]}-${edge[1]}`, Number(edge[2]));
  }
  const edges = [];
  const seen = new Set();
  if (P) {
    for (let i = 0; i < N; i += 1) {
      for (let j = 0; j < N; j += 1) {
        if (i === j) continue;
        const row = P[i][j];
        const vals = [Number(row[0]), Number(row[1]), Number(row[2])];
        let best = 0;
        if (vals[1] > vals[best]) best = 1;
        if (vals[2] > vals[best]) best = 2;
        const sign = best === 0 ? 1 : best === 1 ? -1 : 0;
        if (!sign) continue;
        const key = `${i}-${j}`;
        seen.add(key);
        const real = truth.get(key) || 0;
        edges.push({
          i, j, sign,
          opacity: Math.max(0.15, vals[best]),
          kind: sign === real ? "correct" : "wrong",
        });
      }
    }
  }
  for (const [key, sign] of truth.entries()) {
    if (!sign || seen.has(key)) continue;
    const [i, j] = key.split("-").map(Number);
    edges.push({ i, j, sign, opacity: 0.85, kind: "missed" });
  }
  return edges;
}

function learnedPairs(current, previous) {
  const A = parsePosterior(current);
  const B = parsePosterior(previous);
  const out = new Set();
  if (!A || !B) return out;
  for (let i = 0; i < N; i += 1) {
    for (let j = 0; j < N; j += 1) {
      if (i === j) continue;
      let delta = 0;
      for (let k = 0; k < 3; k += 1) {
        delta = Math.max(delta, Math.abs(Number(A[i][j][k]) - Number(B[i][j][k])));
      }
      if (delta > 0.2) out.add(`${i}-${j}`);
    }
  }
  return out;
}

function curvePath(j, i) {
  const a = POS[j];
  const b = POS[i];
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy) || 1;
  const rad = 0.16 * len;
  const cx = mx - (dy / len) * rad;
  const cy = my + (dx / len) * rad;
  const shrink = 44;
  const sx = a.x + ((cx - a.x) / Math.hypot(cx - a.x, cy - a.y)) * shrink;
  const sy = a.y + ((cy - a.y) / Math.hypot(cx - a.x, cy - a.y)) * shrink;
  const ex = b.x - ((b.x - cx) / Math.hypot(b.x - cx, b.y - cy)) * shrink;
  const ey = b.y - ((b.y - cy) / Math.hypot(b.x - cx, b.y - cy)) * shrink;
  return `M ${sx} ${sy} Q ${cx} ${cy} ${ex} ${ey}`;
}

function stepsOf(records) {
  return records.filter((r) => r.kind === "step");
}

function runStart(records) {
  return records.find((r) => r.kind === "run_start") || null;
}

function runEnd(records) {
  return [...records].reverse().find((r) => r.kind === "run_end") || null;
}

function clampsFor(step) {
  const action = step.action;
  const args = step.args || {};
  const result = step.result || {};
  const clamps = [];
  if (action === "clamp_zero" || action === "clamp_high") {
    const i = nodeIndex(args.node);
    if (i !== null) clamps.push({ i, mode: action === "clamp_zero" ? "zero" : "high" });
  } else if (action === "time_series") {
    const i = nodeIndex(args.node);
    if (i !== null) clamps.push({ i, mode: args.mode === "high" ? "high" : "zero" });
  } else if (action === "double") {
    const a = nodeIndex(args.node_a);
    const b = nodeIndex(args.node_b);
    if (a !== null) clamps.push({ i: a, mode: args.mode_a === "high" ? "high" : "zero" });
    if (b !== null) clamps.push({ i: b, mode: args.mode_b === "high" ? "high" : "zero" });
  } else if (action === "simulate_intervention" || action === "apply_intervention") {
    for (const item of args.clamps || []) {
      const i = nodeIndex(item.node);
      if (i !== null) clamps.push({ i, mode: item.mode === "high" ? "high" : "zero" });
    }
  } else if (action === "plan_intervention") {
    const top = (result.top || [])[0];
    for (const item of (top && top.clamps) || []) {
      const i = nodeIndex(item.node);
      if (i !== null) clamps.push({ i, mode: item.mode === "high" ? "high" : "zero", outline: true });
    }
  }
  return clamps;
}

function asLevels(raw) {
  if (!raw) return null;
  if (Array.isArray(raw) && raw.length >= N) return raw.slice(0, N).map(Number);
  if (typeof raw !== "object") return null;
  const out = [];
  for (let i = 0; i < N; i += 1) {
    const v = raw[`g${i}`];
    if (v === undefined) return null;
    out.push(Number(v));
  }
  return out;
}

function valuesOf(step) {
  const result = step.result || {};
  return asLevels(result.values) || asLevels(result.final_values)
    || asLevels(result.released_after) || asLevels(result.after);
}

function baselineBefore(steps, index) {
  for (let k = index; k >= 0; k -= 1) {
    if (steps[k].action === "measure_steady_state") return valuesOf(steps[k]);
  }
  return null;
}

function edgeColor(edge, graded) {
  if (!graded) return edge.sign > 0 ? "var(--act)" : "var(--rep)";
  if (edge.kind === "correct") return "var(--ok)";
  if (edge.kind === "wrong") return "var(--bad)";
  return "var(--miss)";
}

function ensureGraphShell() {
  if (svg.childElementCount) return;
  const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
  defs.innerHTML = `
    <marker id="arrow-act" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 0 L 10 5 L 0 10 z" fill="context-stroke"></path>
    </marker>`;
  svg.appendChild(defs);
  const edges = document.createElementNS("http://www.w3.org/2000/svg", "g");
  edges.id = "edges";
  const nodes = document.createElementNS("http://www.w3.org/2000/svg", "g");
  nodes.id = "nodes";
  svg.appendChild(edges);
  svg.appendChild(nodes);
  for (let i = 0; i < N; i += 1) {
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", i < 2 ? "node target" : "node");
    g.dataset.node = String(i);
    const ring = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    ring.setAttribute("class", "ring");
    ring.setAttribute("cx", POS[i].x);
    ring.setAttribute("cy", POS[i].y);
    ring.setAttribute("r", i < 2 ? 52 : 42);
    const body = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    body.setAttribute("class", "body");
    body.setAttribute("cx", POS[i].x);
    body.setAttribute("cy", POS[i].y);
    body.setAttribute("r", i < 2 ? 40 : 32);
    body.setAttribute("fill", i < 2 ? "var(--gold)" : "var(--node)");
    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("class", "node-label");
    label.setAttribute("x", POS[i].x);
    label.setAttribute("y", POS[i].y + 1);
    label.textContent = `g${i}`;
    const mark = document.createElementNS("http://www.w3.org/2000/svg", "text");
    mark.setAttribute("class", "mark");
    mark.setAttribute("x", POS[i].x + 36);
    mark.setAttribute("y", POS[i].y - 30);
    g.appendChild(ring);
    g.appendChild(body);
    g.appendChild(label);
    g.appendChild(mark);
    nodes.appendChild(g);
  }
}

function renderEdges(edges, learned, testing, graded) {
  ensureGraphShell();
  const layer = document.getElementById("edges");
  const next = new Map();
  for (const edge of edges) {
    const key = `${edge.i}-${edge.j}`;
    next.set(key, edge);
    let path = state.edgeEls.get(key);
    const isNew = !path;
    if (!path) {
      path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("class", "edge enter");
      path.setAttribute("pathLength", "1");
      path.setAttribute("marker-end", "url(#arrow-act)");
      layer.appendChild(path);
      state.edgeEls.set(key, path);
      path.addEventListener("animationend", () => path.classList.remove("enter"), { once: true });
    }
    path.classList.remove("leave");
    path.setAttribute("d", curvePath(edge.j, edge.i));
    path.setAttribute("stroke", edgeColor(edge, graded));
    const fresh = learned.has(key);
    path.style.opacity = String(edge.opacity);
    path.style.strokeWidth = fresh ? "5" : "2.4";
    path.setAttribute("stroke-dasharray", edge.kind === "missed" || testing.has(key) ? "6 5" : "none");
    if (isNew) path.classList.add("enter");
  }
  for (const [key, path] of state.edgeEls.entries()) {
    if (next.has(key)) continue;
    path.classList.add("leave");
    window.setTimeout(() => {
      if (!state.edgeEls.has(key)) return;
      if (path.classList.contains("leave")) {
        path.remove();
        state.edgeEls.delete(key);
      }
    }, 620);
  }
}

function renderNodes(step, steps, index) {
  const clamps = step ? clampsFor(step) : [];
  const held = new Map(clamps.map((c) => [c.i, c]));
  const values = step ? valuesOf(step) : null;
  const base = step ? baselineBefore(steps, index) : null;
  const onset = {};
  if (step && step.action === "time_series") {
    const order = (step.result && step.result.response_order) || [];
    order.forEach((name, idx) => {
      const i = nodeIndex(name);
      if (i !== null) onset[i] = idx + 1;
    });
  }
  for (let i = 0; i < N; i += 1) {
    const g = svg.querySelector(`g[data-node="${i}"]`);
    const ring = g.querySelector(".ring");
    const mark = g.querySelector(".mark");
    const clamp = held.get(i);
    ring.setAttribute("class", "ring");
    if (clamp && !clamp.outline) {
      ring.classList.add(clamp.mode === "zero" ? "zero" : "high", "pulse");
    } else if (clamp && clamp.outline) {
      ring.classList.add("high");
    }
    let text = "";
    if (values && base && step.action !== "measure_steady_state" && !held.has(i)) {
      const delta = values[i] - base[i];
      if (Math.abs(delta) > 3 * SIGMA) text = delta > 0 ? "▲" : "▼";
    }
    if (onset[i]) text = `${onset[i]}${text ? " " + text : ""}`;
    mark.textContent = text;
  }
}

function typeRationale(text, key) {
  const el = document.getElementById("rationale");
  if (state.typedFor === key) return;
  state.typedFor = key;
  el.textContent = "";
  const full = text || "";
  let n = 0;
  const tick = () => {
    if (state.typedFor !== key) return;
    n += 2;
    el.textContent = full.slice(0, n);
    if (n < full.length) window.setTimeout(tick, 12);
  };
  tick();
}

function chipClass(step) {
  const action = step.action || "";
  if (action === "measure_steady_state") return "measure";
  if (action.startsWith("clamp") || action === "double" || action === "time_series") return "clamp";
  if (action.includes("plan") || action.includes("simulate")) return "plan";
  if (action === "apply_intervention") return "apply";
  return "";
}

function renderPanel(records, steps, index) {
  const start = runStart(records);
  const end = runEnd(records);
  const step = index >= 0 ? steps[index] : null;
  document.getElementById("log-name").textContent = state.logName || "waiting for a log";
  document.getElementById("phase-label").textContent = end ? "reveal" : step ? "live" : "idle";

  const credits = step && step.credits_left != null ? Number(step.credits_left) : BUDGET;
  document.getElementById("credit-num").textContent = String(credits);
  document.getElementById("credit-fill").style.width = `${(credits / BUDGET) * 100}%`;

  if (!step) {
    document.getElementById("step-kicker").textContent = start ? `Seed ${start.seed}` : "No step yet";
    document.getElementById("step-action").textContent = "Stand by";
    document.getElementById("rationale").textContent = "";
  } else {
    const cost = step.cost == null ? "" : ` · ${step.cost} credits`;
    document.getElementById("step-kicker").textContent = `Step ${step.step}${cost}`;
    document.getElementById("step-action").textContent = captionAction(step);
    const said = step.reasoning || (step.args && step.args.summary) || (step.result && step.result.summary) || "";
    typeRationale(said, `${state.logName}:${step.step}`);
  }

  const vals = latestValues(steps, index);
  setBar("g0", vals ? vals[0] : null);
  setBar("g1", vals ? vals[1] : null);

  const timeline = document.getElementById("timeline");
  timeline.innerHTML = "";
  steps.forEach((item, idx) => {
    const chip = document.createElement("span");
    const flipped = item.result && item.result.in_target_state_while_clamped;
    chip.className = `chip ${chipClass(item)}${flipped ? " flip" : ""}${idx === index ? " current" : ""}`;
    chip.textContent = String(item.step);
    timeline.appendChild(chip);
  });

  const ending = document.getElementById("ending");
  if (end && index === steps.length - 1) {
    ending.classList.remove("hidden");
    const applied = [...steps].reverse().find((s) => s.action === "apply_intervention");
    const held = applied && applied.result && applied.result.success;
    const stamp = document.getElementById("stamp");
    stamp.textContent = held ? "HELD ✓" : "DID NOT HOLD";
    stamp.className = `stamp ${held ? "held" : "miss"}`;
    document.getElementById("report").textContent = end.report || "";
  } else {
    ending.classList.add("hidden");
  }
}

function captionAction(step) {
  const args = step.args || {};
  if (step.action === "clamp_zero" || step.action === "clamp_high" || step.action === "time_series") {
    return `${step.action}(${args.node || ""})`;
  }
  if (step.action === "apply_intervention" || step.action === "simulate_intervention") {
    const bits = (args.clamps || []).map((c) => `${c.node} ${c.mode}`);
    return `${step.action} ${bits.join(" + ")}`;
  }
  return step.action || "step";
}

function latestValues(steps, index) {
  for (let k = index; k >= 0; k -= 1) {
    const vals = valuesOf(steps[k]);
    if (vals) return vals;
  }
  return null;
}

function setBar(name, value) {
  const level = document.getElementById(`level-${name}`);
  const bar = document.getElementById(`bar-${name}`);
  if (value == null || Number.isNaN(value)) {
    level.textContent = "—";
    bar.style.height = "8%";
    return;
  }
  level.textContent = value.toFixed(2);
  const pct = Math.max(4, Math.min(100, (Math.max(0, value) / 4) * 100));
  bar.style.height = `${pct}%`;
}

function render() {
  const records = state.records;
  const steps = stepsOf(records);
  if (state.follow && !state.paused) state.stepIndex = steps.length - 1;
  if (state.stepIndex >= steps.length) state.stepIndex = steps.length - 1;
  const index = state.stepIndex;
  const step = index >= 0 ? steps[index] : null;
  const end = runEnd(records);
  const graded = Boolean(end) && index === steps.length - 1;
  const start = runStart(records);
  const prev = index > 0 ? steps[index - 1].edge_posterior : null;
  const learned = step ? learnedPairs(step.edge_posterior, prev) : new Set();
  const edges = graded
    ? gradedEdges(step ? step.edge_posterior : null, start && start.true_edges)
    : beliefEdges(step ? step.edge_posterior : (steps[0] && steps[0].edge_posterior));
  const testing = new Set();
  if (step && !graded) {
    const P = parsePosterior(step.edge_posterior);
    for (const clamp of clampsFor(step)) {
      if (clamp.outline || !P) continue;
      for (let i = 0; i < N; i += 1) {
        if (i === clamp.i) continue;
        const pNone = Number(P[i][clamp.i][2]);
        if (pNone >= 0.2 && pNone <= 0.8) testing.add(`${i}-${clamp.i}`);
      }
    }
  }
  renderEdges(edges, learned, testing, graded);
  renderNodes(step, steps, index);
  renderPanel(records, steps, index);
  let cellStep = step;
  for (let k = index; k >= 0; k -= 1) {
    const action = steps[k].action || "";
    if (action.startsWith("clamp") || action === "double" || action === "time_series"
        || action === "apply_intervention") {
      cellStep = steps[k];
      break;
    }
  }
  playCell(cellStep, start, graded);
}

const cell = {
  canvas: document.getElementById("cell"),
  particles: [],
  frames: null,
  frame: 0,
  playing: false,
  key: "",
  reveal: false,
  truth: [],
  outgoing: Array.from({ length: N }, () => []),
  last: 0,
};

function locus(i) {
  const theta = (2 * Math.PI * i) / N - Math.PI / 2;
  const r = i < 2 ? 46 : 108;
  return { x: 260 + Math.cos(theta) * r, y: 250 + Math.sin(theta) * r };
}

function outgoingEdges(trueEdges) {
  const out = Array.from({ length: N }, () => []);
  for (const edge of trueEdges || []) {
    const target = Number(edge[0]);
    const source = Number(edge[1]);
    const sign = Number(edge[2]);
    if (source >= 0 && source < N && target >= 0 && target < N && sign) {
      out[source].push({ target, sign });
    }
  }
  return out;
}

function hue(i) {
  return `hsl(${(i * 29) % 360} 70% 62%)`;
}

async function playCell(step, start, graded) {
  cell.reveal = graded;
  cell.truth = (start && start.true_edges) || [];
  cell.outgoing = outgoingEdges(cell.truth);
  if (!step) return;
  const params = new URLSearchParams(window.location.search);
  const name = params.get("name") || "";
  const key = `${name}:${step.step}:${graded ? "g" : "b"}`;
  if (cell.key === key) return;
  cell.key = key;
  const query = new URLSearchParams({ step: String(step.step) });
  if (name) query.set("name", name);
  try {
    const res = await fetch(`/api/cell?${query}`, { cache: "no-store" });
    if (!res.ok || cell.key !== key) return;
    const data = await res.json();
    if (!Array.isArray(data.x) || data.x.length === 0) return;
    cell.frames = data;
    cell.frame = 0;
    cell.playing = true;
    cell.last = 0;
    cell.particles = [];
  } catch (err) {
    console.error(err);
  }
}

function spawn(i, prod, gamma, clamps) {
  if (cell.particles.length >= 600) return;
  if (clamps && Number(clamps[String(i)]) === 0) return;
  const rate = Math.max(0, prod[i] || 0);
  if (rate < 0.05) return;
  if (Math.random() > Math.min(0.95, rate * 0.28)) return;
  const home = locus(i);
  const links = cell.outgoing[i] || [];
  const link = links.length ? links[Math.floor(Math.random() * links.length)] : null;
  cell.particles.push({
    i,
    x: home.x + (Math.random() - 0.5) * 14,
    y: home.y + (Math.random() - 0.5) * 14,
    vx: (Math.random() - 0.5) * 0.8,
    vy: (Math.random() - 0.5) * 0.8,
    life: 1,
    decay: 0.004 + 0.004 * (gamma[i] || 1),
    target: link ? link.target : null,
    sign: link ? link.sign : 0,
  });
}

function drawCell(now) {
  const ctx = cell.canvas.getContext("2d");
  const w = cell.canvas.width;
  const h = cell.canvas.height;
  ctx.clearRect(0, 0, w, h);
  const data = cell.frames;
  let levels = Array(N).fill(0.4);
  let prod = Array(N).fill(0.4);
  let phase = "before";
  let clamps = {};
  if (data && data.x && data.x.length) {
    const idx = Math.min(cell.frame, data.x.length - 1);
    levels = data.x[idx];
    prod = data.production[idx];
    phase = data.phase[idx];
    clamps = data.clamps || {};
  }
  const health = Math.max(-1, Math.min(1, (levels[1] - levels[0]) / 3));
  const t = (health + 1) / 2;
  const mix = (a, b) => Math.round(a + (b - a) * t);
  ctx.fillStyle = `rgb(${mix(150, 62)}, ${mix(62, 140)}, ${mix(62, 92)})`;
  ctx.beginPath();
  ctx.ellipse(260, 270, 210, 190, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = "rgba(230, 238, 248, 0.35)";
  ctx.lineWidth = 3;
  ctx.stroke();
  ctx.fillStyle = "rgba(8, 14, 24, 0.55)";
  ctx.beginPath();
  ctx.ellipse(260, 250, 108, 96, 0, 0, Math.PI * 2);
  ctx.fill();

  const gamma = (data && data.gamma) || [];
  if (data && data.x && data.x.length) {
    for (let i = 0; i < N; i += 1) spawn(i, prod, gamma, clamps);
  }
  for (const p of cell.particles) {
    p.x += p.vx + (Math.random() - 0.5) * 0.7;
    p.y += p.vy + (Math.random() - 0.5) * 0.7;
    const dx = p.x - 260;
    const dy = p.y - 270;
    if ((dx * dx) / (200 * 200) + (dy * dy) / (180 * 180) > 1) {
      p.vx *= -1;
      p.vy *= -1;
    }
    if (cell.reveal && p.target != null) {
      const dest = locus(p.target);
      p.x += (dest.x - p.x) * 0.045;
      p.y += (dest.y - p.y) * 0.045;
    }
    p.life -= p.decay;
    const color = cell.reveal && p.sign
      ? (p.sign > 0 ? "#4c9be8" : "#e08a3c")
      : hue(p.i);
    ctx.globalAlpha = Math.max(0, p.life);
    ctx.shadowColor = color;
    ctx.shadowBlur = 8;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;
    ctx.globalAlpha = 1;
  }
  cell.particles = cell.particles.filter((p) => p.life > 0);

  for (let i = 0; i < N; i += 1) {
    const p = locus(i);
    const held = clamps[String(i)];
    const glow = i < 2 ? 22 : 15;
    ctx.beginPath();
    ctx.fillStyle = i < 2 ? "#e6c15a" : "#d5deea";
    if (held === 0) ctx.fillStyle = "#6d7786";
    if (held && held > 1) ctx.fillStyle = "#fff1b8";
    ctx.arc(p.x, p.y, glow, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#101820";
    ctx.font = i < 2 ? "18px Consolas, monospace" : "15px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`g${i}`, p.x, p.y + 1);
  }

  document.getElementById("cell-phase").textContent = phase;
  if (cell.playing && data && data.x.length) {
    const span = 5000;
    const dt = span / Math.max(1, data.x.length - 1);
    if (!cell.last) cell.last = now;
    if (now - cell.last >= dt) {
      cell.last = now;
      if (cell.frame < data.x.length - 1) cell.frame += 1;
      else cell.playing = false;
    }
  }
  requestAnimationFrame(drawCell);
}

requestAnimationFrame(drawCell);

async function poll() {
  try {
    const params = new URLSearchParams(window.location.search);
    const name = params.get("name");
    const url = name ? `/api/log?name=${encodeURIComponent(name)}` : "/api/log";
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) return;
    const records = await res.json();
    if (!Array.isArray(records)) return;
    const label = name || "newest log";
    const changed = records.length !== state.records.length || label !== state.logName;
    state.records = records;
    state.logName = label;
    if (changed) render();
  } catch (err) {
    console.error(err);
  }
}

document.addEventListener("keydown", (ev) => {
  const steps = stepsOf(state.records);
  if (ev.key === "l" || ev.key === "L") {
    state.light = !state.light;
    document.body.classList.toggle("light", state.light);
  } else if (ev.key === " ") {
    ev.preventDefault();
    state.paused = !state.paused;
    state.follow = !state.paused;
    document.getElementById("phase-label").textContent = state.paused ? "paused" : "live";
  } else if (ev.key === "ArrowLeft") {
    state.paused = true;
    state.follow = false;
    state.stepIndex = Math.max(0, state.stepIndex - 1);
    render();
  } else if (ev.key === "ArrowRight") {
    state.paused = true;
    state.follow = false;
    state.stepIndex = Math.min(steps.length - 1, state.stepIndex + 1);
    render();
  }
});

ensureGraphShell();
render();
poll();
window.setInterval(poll, POLL_MS);
