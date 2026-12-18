/* Live projector view. Renders only from /api/log. No external requests. */

const N = 12;
const BUDGET = 20;
const SIGMA = 0.2;
const POLL_MS = 500;

const state = {
  records: [],
  logName: "",
  runId: "",
  follow: true,
  paused: false,
  stepIndex: -1,
  light: false,
  typedFor: "",
  faultLevels: null,
  playTimer: 0,
  runBusy: false,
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

function plainAction(step) {
  const args = step.args || {};
  if (step.action === "measure_steady_state") return "Measure the cell";
  if (step.action === "clamp_zero") return `Knock out ${args.node || "a gene"}`;
  if (step.action === "clamp_high") return `Overexpress ${args.node || "a gene"}`;
  if (step.action === "double") {
    return `${clampPhrase(args.node_a, args.mode_a)} and ${clampPhrase(args.node_b, args.mode_b)}`;
  }
  if (step.action === "time_series") {
    return `${clampPhrase(args.node, args.mode || "zero")}, watched over time`;
  }
  if (step.action === "score_candidates" || step.action === "get_beliefs") return "Update the believed links";
  if (step.action === "plan_intervention") return "Choose a treatment";
  if (step.action === "simulate_intervention") return `Simulate ${treatmentPhrase(args)}`;
  if (step.action === "apply_intervention") return `Apply ${treatmentPhrase(args)}, then let go`;
  if (step.action === "write_report") return "Reveal what was hidden";
  return captionAction(step);
}

function guideText(step, steps, end, index) {
  if (!steps.length && !runStart(state.records)) {
    return "Waiting for a run. Press New run to start from a fresh disease cell.";
  }
  if (index < 0 || !step) {
    return "The cell is stuck: g0 is high and g1 is low. The links between the 12 genes are hidden. The agent has 20 credits to find a treatment that flips the cell and keeps it flipped after release.";
  }
  if (end && index === steps.length - 1) {
    return "The hidden network is revealed. Green arrows were right, red had the wrong sign, and dashed arrows were missed. The agent needed the lever that flips the cell, not a perfect map.";
  }
  if (step.action === "measure_steady_state") {
    return "It measures every gene without changing the cell. That costs 1 credit and shows the disease state.";
  }
  if (step.action === "clamp_zero" || step.action === "clamp_high" || step.action === "double" || step.action === "time_series") {
    return "Knockout forces a gene to 0. Overexpression forces it high. The other genes then settle, and a moved gene gets an up or down mark on the graph.";
  }
  if (step.action === "plan_intervention" || step.action === "simulate_intervention") {
    return "It picks the treatment most likely to flip g0 and g1, including across networks that still fit the evidence.";
  }
  if (step.action === "apply_intervention") {
    return "It applies the treatment, then releases it. The cure counts only if the cell stays healthy after release.";
  }
  if (step.action === "write_report") {
    return "The run is over. The next view reveals which believed arrows matched the hidden network.";
  }
  return "It updates which links it believes in. Blue means activates, orange means represses, and a fainter arrow means it is less sure.";
}

function renderPanel(records, steps, index) {
  const start = runStart(records);
  const end = runEnd(records);
  const step = index >= 0 ? steps[index] : null;
  document.getElementById("log-name").textContent = state.logName || "waiting for a log";
  document.getElementById("phase-label").textContent = state.paused ? "paused" : end && index === steps.length - 1 ? "reveal" : step ? "watching" : "disease state";
  document.getElementById("guide").textContent = guideText(step, steps, end, index);

  const credits = step && step.credits_left != null ? Number(step.credits_left) : BUDGET;
  document.getElementById("credit-num").textContent = String(credits);
  document.getElementById("credit-fill").style.width = `${(credits / BUDGET) * 100}%`;

  if (!step) {
    document.getElementById("step-kicker").textContent = start ? `Seed ${start.seed} · disease state` : "Disease state";
    document.getElementById("step-action").textContent = "Before any experiment";
    document.getElementById("rationale").textContent = "g0 is high, g1 is low, and nothing has been clamped yet.";
    state.typedFor = "";
  } else {
    const cost = step.cost == null ? "" : ` · ${step.cost} ${Number(step.cost) === 1 ? "credit" : "credits"}`;
    document.getElementById("step-kicker").textContent = `Step ${step.step} · ${captionAction(step)}${cost}`;
    document.getElementById("step-action").textContent = plainAction(step);
    const said = step.reasoning || (step.args && step.args.summary) || (step.result && step.result.summary) || "";
    typeRationale(said, `${state.runId}:${step.step}`);
  }

  const measured = index >= 0 ? latestValues(steps, index) : null;
  const vals = measured || state.faultLevels;
  setBar("g0", vals ? vals[0] : null);
  setBar("g1", vals ? vals[1] : null);

  const timeline = document.getElementById("timeline");
  timeline.innerHTML = "";
  steps.forEach((item, idx) => {
    const chip = document.createElement("button");
    chip.type = "button";
    const flipped = item.result && item.result.in_target_state_while_clamped;
    chip.className = `chip ${chipClass(item)}${flipped ? " flip" : ""}${idx === index ? " current" : ""}`;
    chip.textContent = String(item.step);
    chip.title = `Step ${item.step}: ${captionAction(item)}`;
    chip.addEventListener("click", () => showStep(idx));
    timeline.appendChild(chip);
  });
  syncControls(steps.length);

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

function clampPhrase(node, mode) {
  const name = node || "a gene";
  return mode === "zero" || mode === "low" ? `knockout ${name}` : `overexpression ${name}`;
}

function treatmentPhrase(args) {
  const bits = (args.clamps || []).map((c) => clampPhrase(c.node, c.mode));
  return bits.length ? bits.join(" and ") : "the treatment";
}

function captionAction(step) {
  const args = step.args || {};
  if (step.action === "clamp_zero") return `knockout ${args.node || ""}`.trim();
  if (step.action === "clamp_high") return `overexpression ${args.node || ""}`.trim();
  if (step.action === "time_series") return `${clampPhrase(args.node, args.mode || "zero")} over time`;
  if (step.action === "double") {
    return `${clampPhrase(args.node_a, args.mode_a)} and ${clampPhrase(args.node_b, args.mode_b)}`;
  }
  if (step.action === "apply_intervention" || step.action === "simulate_intervention") {
    return `${step.action} ${treatmentPhrase(args)}`;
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

function renderLegend(graded) {
  document.getElementById("legend-belief").classList.toggle("hidden", graded);
  document.getElementById("legend-graded").classList.toggle("hidden", !graded);
}

function render() {
  const records = state.records;
  const steps = stepsOf(records);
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
  renderLegend(graded);
  renderPanel(records, steps, index);
  let cellStep = null;
  for (let k = index; k >= 0; k -= 1) {
    const action = steps[k].action || "";
    if (action.startsWith("clamp") || action === "double" || action === "time_series"
        || action === "apply_intervention") {
      cellStep = steps[k];
      break;
    }
  }
  if (cellStep) playCell(cellStep, start, graded);
  else playFault(start);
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

function phaseLabel(phase, clamps) {
  if (phase === "before") return "disease state";
  if (phase === "released") return "released";
  if (phase === "clamped") {
    const holds = Object.entries(clamps || {});
    if (holds.length === 1) {
      const [node, level] = holds[0];
      return Number(level) === 0 ? `knockout g${node}` : `overexpression g${node}`;
    }
    if (holds.length > 1) {
      return holds.map(([node, level]) => (Number(level) === 0 ? `knockout g${node}` : `overexpression g${node}`)).join(", ");
    }
    return "holding a gene";
  }
  return phase || "disease state";
}

async function playFault(start) {
  cell.reveal = false;
  cell.truth = (start && start.true_edges) || [];
  cell.outgoing = outgoingEdges(cell.truth);
  if (!start) return;
  const params = new URLSearchParams(window.location.search);
  const name = params.get("name") || "";
  const key = `${state.runId}:fault`;
  if (cell.key === key) return;
  cell.key = key;
  const query = new URLSearchParams({ step: "0" });
  if (name) query.set("name", name);
  try {
    const res = await fetch(`/api/cell?${query}`, { cache: "no-store" });
    if (!res.ok || cell.key !== key) return;
    const data = await res.json();
    if (!Array.isArray(data.x) || data.x.length === 0) return;
    cell.frames = data;
    cell.frame = 0;
    cell.playing = false;
    cell.last = 0;
    cell.particles = [];
    state.faultLevels = data.x[0];
    if (state.stepIndex < 0) {
      setBar("g0", state.faultLevels[0]);
      setBar("g1", state.faultLevels[1]);
    }
  } catch (err) {
    console.error(err);
  }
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
    vx: (Math.random() - 0.5) * 0.35,
    vy: (Math.random() - 0.5) * 0.35,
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
  ctx.strokeStyle = "rgba(255, 255, 255, 0.16)";
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = "rgba(0, 0, 0, 0.38)";
  ctx.beginPath();
  ctx.ellipse(260, 250, 108, 96, 0, 0, Math.PI * 2);
  ctx.fill();

  for (let source = 0; source < N; source += 1) {
    const from = locus(source);
    for (const link of cell.outgoing[source] || []) {
      const to = locus(link.target);
      ctx.strokeStyle = link.sign > 0 ? "rgba(126, 173, 212, 0.34)" : "rgba(208, 146, 88, 0.34)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(from.x, from.y);
      ctx.lineTo(to.x, to.y);
      ctx.stroke();
    }
  }

  const gamma = (data && data.gamma) || [];
  if (data && data.x && data.x.length) {
    for (let i = 0; i < N; i += 1) spawn(i, prod, gamma, clamps);
  }
  for (const p of cell.particles) {
    p.x += p.vx + (Math.random() - 0.5) * 0.25;
    p.y += p.vy + (Math.random() - 0.5) * 0.25;
    const dx = p.x - 260;
    const dy = p.y - 270;
    if ((dx * dx) / (200 * 200) + (dy * dy) / (180 * 180) > 1) {
      p.vx *= -1;
      p.vy *= -1;
    }
    if (p.target != null) {
      const dest = locus(p.target);
      p.x += (dest.x - p.x) * 0.06;
      p.y += (dest.y - p.y) * 0.06;
    }
    p.life -= p.decay;
    const color = p.sign
      ? (p.sign > 0 ? "#7eadd4" : "#d09258")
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
    ctx.fillStyle = i < 2 ? "#d4b36a" : "#ececec";
    if (held === 0) ctx.fillStyle = "#6a6a6a";
    if (held && held > 1) ctx.fillStyle = "#f3e2b0";
    ctx.arc(p.x, p.y, glow, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#171717";
    ctx.font = i < 2 ? "18px Consolas, monospace" : "15px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`g${i}`, p.x, p.y + 1);
  }

  document.getElementById("cell-phase").textContent = phaseLabel(phase, clamps);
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
    const start = runStart(records);
    const runId = (start && start.run_id) || label;
    const changed = records.length !== state.records.length || label !== state.logName || runId !== state.runId;
    const fresh = runId !== state.runId;
    state.records = records;
    state.logName = label;
    if (fresh) {
      state.runId = runId;
      state.stepIndex = -1;
      state.follow = true;
      state.paused = false;
      state.faultLevels = null;
      state.typedFor = "";
      cell.key = "";
      clearPlay();
    }
    if (changed) render();
    if (fresh || (state.follow && !state.paused)) schedulePlay();
  } catch (err) {
    console.error(err);
  }
  pollRun();
}

function clearPlay() {
  if (state.playTimer) window.clearTimeout(state.playTimer);
  state.playTimer = 0;
}

function dwellMs(step) {
  if (!step) return 4200;
  if (step.action === "apply_intervention") return 7000;
  if (step.action === "write_report") return 5200;
  return 3000;
}

function schedulePlay() {
  if (state.playTimer || state.paused || !state.follow) return;
  const steps = stepsOf(state.records);
  if (state.stepIndex < 0 && !steps.length) return;
  const atEnd = state.stepIndex >= 0 && state.stepIndex >= steps.length - 1;
  if (atEnd && !runEnd(state.records)) return;
  const step = state.stepIndex >= 0 ? steps[state.stepIndex] : null;
  state.playTimer = window.setTimeout(() => {
    state.playTimer = 0;
    if (state.paused || !state.follow) return;
    const latest = stepsOf(state.records);
    if (state.stepIndex < latest.length - 1) {
      state.stepIndex += 1;
      render();
      schedulePlay();
      return;
    }
    if (runEnd(state.records)) {
      state.follow = false;
      state.paused = true;
      syncControls(latest.length);
    }
  }, dwellMs(step));
}

function watchAgain() {
  state.stepIndex = -1;
  state.follow = true;
  state.paused = false;
  state.typedFor = "";
  cell.key = "";
  clearPlay();
  render();
  schedulePlay();
}

function showStep(index) {
  const steps = stepsOf(state.records);
  clearPlay();
  state.paused = true;
  state.follow = false;
  state.stepIndex = Math.max(-1, Math.min(steps.length - 1, index));
  render();
}

function togglePause() {
  if (!state.paused) {
    state.paused = true;
    state.follow = false;
    clearPlay();
    syncControls(stepsOf(state.records).length);
    document.getElementById("phase-label").textContent = "paused";
    return;
  }
  const steps = stepsOf(state.records);
  state.paused = false;
  state.follow = true;
  if (runEnd(state.records) && state.stepIndex >= steps.length - 1) state.stepIndex = -1;
  render();
  schedulePlay();
}

async function pollRun() {
  try {
    const res = await fetch("/api/run", { cache: "no-store" });
    if (!res.ok) return;
    const info = await res.json();
    state.runBusy = Boolean(info.running);
    const button = document.getElementById("btn-run");
    button.disabled = state.runBusy;
    button.textContent = state.runBusy ? "Run in progress" : "New run";
    if (info.error && !state.runBusy) {
      document.getElementById("guide").textContent = `The new run stopped: ${info.error}. Watch again plays the last recording.`;
    }
  } catch (err) {
    console.error(err);
  }
}

async function startNewRun() {
  const button = document.getElementById("btn-run");
  button.disabled = true;
  try {
    const res = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed: 3 }),
    });
    const info = await res.json();
    if (!res.ok) {
      document.getElementById("guide").textContent = info.error || "The new run could not start.";
      button.disabled = false;
      return;
    }
    if (window.location.search) window.location.search = "";
    document.getElementById("guide").textContent = "A new disease cell is starting. The agent will work through it live.";
  } catch (err) {
    console.error(err);
    button.disabled = false;
  }
}

function toggleLight() {
  state.light = !state.light;
  document.body.classList.toggle("light", state.light);
  syncControls(stepsOf(state.records).length);
}

function syncControls(stepCount) {
  const prev = document.getElementById("btn-prev");
  const next = document.getElementById("btn-next");
  const pause = document.getElementById("btn-pause");
  const light = document.getElementById("btn-light");
  prev.disabled = state.stepIndex < 0;
  next.disabled = stepCount === 0 || state.stepIndex >= stepCount - 1;
  pause.textContent = state.paused ? "Follow live" : "Pause";
  light.textContent = state.light ? "Dark mode" : "Light mode";
}

document.getElementById("btn-prev").addEventListener("click", () => showStep(state.stepIndex - 1));
document.getElementById("btn-next").addEventListener("click", () => showStep(state.stepIndex + 1));
document.getElementById("btn-pause").addEventListener("click", togglePause);
document.getElementById("btn-watch").addEventListener("click", watchAgain);
document.getElementById("btn-run").addEventListener("click", startNewRun);
document.getElementById("btn-light").addEventListener("click", toggleLight);

document.addEventListener("keydown", (ev) => {
  if (ev.key === "l" || ev.key === "L") {
    toggleLight();
  } else if (ev.key === " ") {
    ev.preventDefault();
    togglePause();
  } else if (ev.key === "ArrowLeft") {
    showStep(state.stepIndex - 1);
  } else if (ev.key === "ArrowRight") {
    showStep(state.stepIndex + 1);
  }
});

ensureGraphShell();
render();
poll();
window.setInterval(poll, POLL_MS);
