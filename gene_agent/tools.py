"""Tool implementations and credit accounting. The budget is enforced here, never only in a prompt.

Each tool is registered with its Anthropic schema (`input_schema`, not `parameters`) and the
COST key it is charged under. A refusal (not enough credits, unknown node, bad args) goes back
to the conversation as a plain string so the agent can replan.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from gene_agent import sim

COST = {"measure": 1, "clamp_zero": 2, "clamp_high": 2,
        "double": 3, "time_series": 4, "apply_intervention": 3}

N_NODES = 12
TARGETS = ("g0", "g1")
BUDGET = 20


@dataclass
class State:
    seed: int = 0
    credits: int = BUDGET
    n_nodes: int = N_NODES
    targets: tuple[str, ...] = TARGETS
    phase: str = "discovery"
    done: bool = False
    report: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)  # compact experiment summaries
    rng: np.random.Generator = field(init=False)
    net: sim.Network = field(init=False, repr=False)  # the hidden network

    def __post_init__(self) -> None:
        # The one seeded generator every random draw goes through. The hidden network is
        # its first draw, so the seed alone fixes it.
        self.rng = np.random.default_rng(self.seed)
        key = (self.seed, self.n_nodes)
        if key not in _NETWORKS:
            net = sim.generate_network(self.rng, self.n_nodes)
            _NETWORKS[key] = (net, self.rng.bit_generator.state)
        self.net, rng_state = _NETWORKS[key]
        self.rng.bit_generator.state = rng_state

    @property
    def nodes(self) -> list[str]:
        return [f"g{i}" for i in range(self.n_nodes)]


# (seed, n_nodes) -> (network, rng state right after generating it). Generation takes seconds.
_NETWORKS: dict[tuple[int, int], tuple[sim.Network, dict[str, Any]]] = {}


def charge(state: State, action: str) -> str | None:
    """Deduct credits for `action`. Returns a refusal string if unaffordable, else None."""
    cost = COST[action]
    if cost > state.credits:
        return (f"Not enough credits for {action} (costs {cost}). "
                f"Remaining: {state.credits}")
    state.credits -= cost
    return None


@dataclass
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    fn: Callable[..., Any]
    cost_key: str | None = None  # None = free
    required: tuple[str, ...] = ()
    validate: Callable[..., str | None] | None = None  # runs before charging; str = refusal

    @property
    def cost(self) -> int:
        return COST[self.cost_key] if self.cost_key else 0

    def schema(self) -> dict[str, Any]:
        # Every tool takes a rationale: the reasoning panel must not depend on the model
        # choosing to emit text. Required on paid experiments and on free tools.
        required = list(self.required) + ["rationale"]
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {**self.properties, "rationale": RATIONALE_SCHEMA},
                "required": required,
                "additionalProperties": False,
            },
        }


RATIONALE_SCHEMA = {
    "type": "string",
    "description": "One or two sentences: why this is the most useful next step.",
}


TOOLS: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    TOOLS[tool.name] = tool
    return tool


def tool_schemas() -> list[dict[str, Any]]:
    return [t.schema() for t in TOOLS.values()]


@dataclass
class ToolOutcome:
    """What one tool call produced: the value sent back to the model, and what was charged."""
    content: Any          # dict on success, str on refusal/error
    cost: int = 0
    is_error: bool = False


def run_tool(state: State, name: str, args: dict[str, Any]) -> ToolOutcome:
    tool = TOOLS.get(name)
    args = {k: v for k, v in args.items() if k != "rationale"}  # logged by the caller
    if tool is None:
        return ToolOutcome(f"Unknown tool {name!r}. Available: {sorted(TOOLS)}", is_error=True)

    missing = [k for k in tool.required if k not in args]
    if missing:
        return ToolOutcome(f"{name} is missing arguments: {missing}", is_error=True)

    bad = _check_nodes(state, args) or (tool.validate and tool.validate(state, **args))
    if bad:
        return ToolOutcome(bad, is_error=True)

    if tool.cost_key:
        refusal = charge(state, tool.cost_key)
        if refusal:
            return ToolOutcome(refusal, is_error=True)

    result = tool.fn(state, **args)
    # Paid results tell the agent what phase the budget is in. The prompt rule alone
    # was skipped on seed 9: discovery continued past 7 credits and the one lever was never tested.
    if tool.cost_key and isinstance(result, dict):
        result = {**result, "next": next_hint(state)}
    return ToolOutcome(result, cost=tool.cost)


def _clamp_phrase(clamps: dict[Any, Any]) -> str:
    bits = []
    for j, level in sorted(clamps.items(), key=lambda kv: int(kv[0])):
        mode = "zero" if float(level) == 0.0 else "high"
        bits.append(f"clamp_{mode}(g{int(j)})")
    return " + ".join(bits) if bits else "that clamp set"


def next_hint(state: State) -> str:
    """One short instruction from credits and whether a flip has been observed."""
    if any(h.get("kind") == "apply_intervention" and h.get("success") for h in state.history):
        return "report: call write_report"
    flip = None
    for h in state.history:
        if h.get("in_target_state_while_clamped") and h.get("clamps"):
            flip = h
    if flip is not None:
        return ("apply: simulate_intervention then apply_intervention on "
                + _clamp_phrase(flip["clamps"]))
    if state.credits <= 7:
        return ("confirm: call plan_intervention, then run its top single-clamp "
                "candidate that you have not tested yet. Keep confirming while "
                "credits still cover one clamp and apply_intervention")
    return "discover"


def _check_nodes(state: State, args: dict[str, Any]) -> str | None:
    """Validate node-name arguments before charging, so a typo never costs credits."""
    for key, value in args.items():
        if key.startswith("node") and value not in state.nodes:
            return f"Unknown node {value!r} for {key}. Nodes are {state.nodes[0]}..{state.nodes[-1]}."
    return None


# --- tools -------------------------------------------------------------------------------

def _list_nodes(state: State) -> dict[str, Any]:
    return {
        "nodes": state.nodes,
        "count": state.n_nodes,
        "target_nodes": list(state.targets),
        "costs": COST,
        "credits_left": state.credits,
    }


def _write_report(state: State, summary: str) -> dict[str, Any]:
    state.report = summary
    state.done = True
    return {"ok": True, "credits_left": state.credits}


register(Tool(
    name="list_nodes",
    description=("List the node names, how many there are, which are the target nodes that "
                 "define the system state, and the credit cost of every experiment. Free."),
    properties={},
    fn=_list_nodes,
))

register(Tool(
    name="write_report",
    description=("Finish the run with a short final summary: what you learned about the network, "
                 "the intervention you chose and whether it worked. Ends the run. Free."),
    properties={"summary": {"type": "string", "description": "Final summary, a few sentences."}},
    required=("summary",),
    fn=_write_report,
))


# --- experiments (each runs from a fresh fault state on the hidden network) ---------------
#
# state.history gets one record per experiment: the raw noisy readout for infer.py
# ("values", with its noise sd "values_sd"), the clamps as {node index: level}, and a
# one-line "summary". The model only ever sees the compact tool result.

MODES = {"zero": 0.0, "high": sim.X_MAX}
MAX_INTERVENTION_SIZE = 2
TS_DURATION = (2.0, 30.0)
TS_DEFAULT_DURATION = 10.0
TS_TAIL = 10  # samples averaged for a time series' final value
TS_PERSIST = 3  # onset needs the smoothed signal beyond threshold for this many samples

MODE_SCHEMA = {"type": "string", "enum": list(MODES),
               "description": "zero = clamp the node to 0; high = clamp it to its maximum level."}
NODE_SCHEMA = {"type": "string", "description": "Node name, e.g. g3. Not a target node."}


def _idx(name: str) -> int:
    return int(name[1:])


def _name(i: int) -> str:
    return f"g{i}"


def _round(x: np.ndarray) -> list[float]:
    return [round(float(v), 2) for v in x]


def _label(clamps: dict[int, float]) -> str:
    return " + ".join(f"clamp_{'zero' if v == 0 else 'high'}({_name(i)})"
                      for i, v in clamps.items())


def _refuse_targets(state: State, names: list[Any]) -> str | None:
    hit = [n for n in names if n in state.targets]
    if hit:
        return (f"{', '.join(hit)} is a target node: the readout that defines the system state, "
                f"not a lever. Target nodes cannot be clamped. No credits charged.")
    return None


def _refuse_mode(*modes: Any) -> str | None:
    bad = [m for m in modes if m not in MODES]
    return f"Unknown mode {bad[0]!r}. Use one of {list(MODES)}. No credits charged." if bad else None


def _baseline(state: State) -> tuple[np.ndarray, int] | None:
    reads = [h["values"] for h in state.history if h["kind"] == "measure"]
    return (np.mean(reads, axis=0), len(reads)) if reads else None


def _in_target_while_clamped(x: np.ndarray) -> bool:
    """Target basin on the noisy readout. Same rule as sim.in_target (the 6*SIGMA gap
    is the safety margin so a noisy near-miss is not called a flip)."""
    return sim.in_target(x)


def _moved(state: State, x: np.ndarray, sd: float,
           held: set[int] | None = None) -> dict[str, float] | None:
    """Nodes that moved clearly beyond noise relative to the measured baseline (signed change)."""
    base = _baseline(state)
    if base is None:
        return None
    mean, k = base
    delta = x - mean
    thr = 3 * np.hypot(sd, sim.SIGMA / np.sqrt(k))
    skip = held or set()
    return {_name(i): round(float(d), 2) for i, d in enumerate(delta)
            if abs(d) > thr and i not in skip}


def _steady_experiment(state: State, kind: str, clamps: dict[int, float]) -> dict[str, Any]:
    x = sim.measure(state.net, state.rng, clamps or None)
    moved = _moved(state, x, sim.SIGMA, set(clamps)) if clamps else None
    label = _label(clamps) if clamps else "measure_steady_state"
    if not clamps:
        n_reads = sum(h["kind"] == "measure" for h in state.history) + 1
        summary = f"{label}: baseline read #{n_reads}"
    elif moved is None:
        summary = f"{label}: values recorded (no baseline measured yet)"
    else:
        summary = f"{label}: moved {moved or 'nothing beyond noise'}"
    flipped = _in_target_while_clamped(x) if clamps else False
    if clamps:
        summary = f"{summary}; in_target_state_while_clamped={flipped}"
    rec: dict[str, Any] = {"kind": kind, "clamps": clamps, "values": x,
                           "values_sd": sim.SIGMA, "summary": summary}
    if clamps:
        rec["in_target_state_while_clamped"] = flipped
    state.history.append(rec)
    out: dict[str, Any] = {"experiment": label, "values": dict(zip(state.nodes, _round(x)))}
    if clamps:
        out["moved_vs_baseline"] = (moved if moved is not None
                                    else "no baseline yet: run measure_steady_state to compare")
        out["in_target_state_while_clamped"] = flipped
    return out


def _measure(state: State) -> dict[str, Any]:
    return _steady_experiment(state, "measure", {})


def _clamp_zero(state: State, node: str) -> dict[str, Any]:
    return _steady_experiment(state, "clamp_zero", {_idx(node): MODES["zero"]})


def _clamp_high(state: State, node: str) -> dict[str, Any]:
    return _steady_experiment(state, "clamp_high", {_idx(node): MODES["high"]})


def _double(state: State, node_a: str, node_b: str, mode_a: str, mode_b: str) -> dict[str, Any]:
    clamps = {_idx(node_a): MODES[mode_a], _idx(node_b): MODES[mode_b]}
    return _steady_experiment(state, "double", clamps)


def _onset(tp: np.ndarray, dev: np.ndarray, thr: float) -> float | None:
    """First time the deviation stays beyond thr for TS_PERSIST consecutive samples."""
    beyond = np.abs(dev) > thr
    run = np.convolve(beyond, np.ones(TS_PERSIST, dtype=int), mode="valid") == TS_PERSIST
    hits = np.nonzero(run)[0]
    return round(float(tp[hits[0]]), 2) if len(hits) else None


def _time_series(state: State, node: str, mode: str,
                 duration: float = TS_DEFAULT_DURATION) -> dict[str, Any]:
    j = _idx(node)
    clamps = {j: MODES[mode]}
    t, X = sim.time_series(state.net, state.rng, clamps, float(duration))
    pre_rows = t < sim.DEAD_TIME
    pre = X[pre_rows].mean(0)
    end = X[-TS_TAIL:].mean(0)
    change = end - pre
    change_thr = 3 * sim.SIGMA * np.sqrt(1 / pre_rows.sum() + 1 / TS_TAIL)

    post = ~pre_rows
    tp = t[post] - sim.DEAD_TIME
    Xp = X[post]
    smooth = np.vstack([Xp[:1], (Xp[:-2] + Xp[1:-1] + Xp[2:]) / 3, Xp[-1:]])
    onset: dict[str, float | None] = {}
    for i, name in enumerate(state.nodes):
        if i == j:
            onset[name] = 0.0
        elif abs(change[i]) > change_thr:
            onset[name] = _onset(tp, smooth[:, i] - pre[i], 3 * sim.SIGMA)
        else:
            onset[name] = None
    responders = sorted((n for n, v in onset.items() if v is not None and n != node),
                        key=lambda n: onset[n])
    changed = {n: round(float(change[_idx(n)]), 2) for n in responders}

    label = f"time_series {_label(clamps)} for {float(duration):g}"
    order = ", ".join(f"{n}({changed[n]:+.2f} @ {onset[n]})" for n in responders)
    flipped = _in_target_while_clamped(end)
    state.history.append({
        "kind": "time_series", "clamps": clamps, "values": end,
        "values_sd": sim.SIGMA / np.sqrt(TS_TAIL), "pre": pre, "onset": onset,
        "in_target_state_while_clamped": flipped,
        "summary": f"{label}: responders in order {order or 'none'}; "
                   f"in_target_state_while_clamped={flipped}",
    })
    return {
        "experiment": label,
        "perturbation_takes_effect_at": sim.DEAD_TIME,
        "onset": onset,
        "change": changed,
        "response_order": responders,
        "final_values": dict(zip(state.nodes, _round(end))),
        "in_target_state_while_clamped": flipped,
        "note": ("onset = time after the perturbation takes effect until the node clearly "
                 "moves (null = did not move; the clamped node is 0). change = final minus "
                 "pre-perturbation level. Direct targets of the clamped node move first; nodes "
                 "further downstream lag."),
    }


def _apply_intervention(state: State, clamps: list[dict[str, str]]) -> dict[str, Any]:
    cl = {_idx(c["node"]): MODES[c["mode"]] for c in clamps}
    out = sim.intervene(state.net, cl)
    noisy = {k: np.asarray(out[k]) + state.rng.normal(0.0, sim.SIGMA, state.n_nodes)
             for k in ("before", "after", "released_after")}
    state.phase = "intervention"
    verdict = "reached the target state and held after release" if out["success"] else "failed"
    state.history.append({"kind": "apply_intervention", "clamps": cl, "values": noisy["after"],
                          "values_sd": sim.SIGMA, "success": out["success"],
                          "summary": f"apply_intervention {_label(cl)}: {verdict}"})
    return {
        "intervention": _label(cl),
        "before": _round(noisy["before"]),
        "after": _round(noisy["after"]),
        "released_after": _round(noisy["released_after"]),
        "success": out["success"],
        "note": (f"Values are g0..g{state.n_nodes - 1}. before = fault state, after = with the "
                 f"clamps held, released_after = clamps removed and the system left to settle. "
                 f"success = {verdict}."),
    }


def _validate_single(state: State, node: Any = None, **_: Any) -> str | None:
    return _refuse_targets(state, [node])


def _validate_double(state: State, node_a: Any = None, node_b: Any = None,
                     mode_a: Any = None, mode_b: Any = None, **_: Any) -> str | None:
    if node_a == node_b:
        return "double needs two different nodes. No credits charged."
    return _refuse_targets(state, [node_a, node_b]) or _refuse_mode(mode_a, mode_b)


def _validate_time_series(state: State, node: Any = None, mode: Any = None,
                          duration: Any = TS_DEFAULT_DURATION, **_: Any) -> str | None:
    lo, hi = TS_DURATION
    if not isinstance(duration, int | float) or not lo <= duration <= hi:
        return f"duration must be a number in [{lo:g}, {hi:g}]. No credits charged."
    return _refuse_targets(state, [node]) or _refuse_mode(mode)


def _validate_clamps(state: State, clamps: Any = None, **_: Any) -> str | None:
    if (not isinstance(clamps, list) or not 1 <= len(clamps) <= MAX_INTERVENTION_SIZE
            or not all(isinstance(c, dict) and {"node", "mode"} <= set(c) for c in clamps)):
        return (f"clamps must be a list of 1-{MAX_INTERVENTION_SIZE} objects "
                f'{{"node": "g3", "mode": "zero"|"high"}}. No credits charged.')
    names = [c["node"] for c in clamps]
    unknown = [n for n in names if n not in state.nodes]
    if unknown:
        return f"Unknown node {unknown[0]!r} in clamps. No credits charged."
    if len(set(names)) != len(names):
        return "Each node may appear only once in clamps. No credits charged."
    return _refuse_targets(state, names) or _refuse_mode(*(c["mode"] for c in clamps))


register(Tool(
    name="measure_steady_state",
    description=("Measure every node in the unperturbed fault state (noisy readout). Repeat "
                 "reads average out noise; clamp results are compared against these. 1 credit."),
    properties={},
    fn=_measure,
    cost_key="measure",
))

register(Tool(
    name="clamp_zero",
    description=("Clamp one node to zero and hold it, let the system settle from a fresh fault "
                 "state, and measure every node. Removes that node's influence on its targets. "
                 "Target nodes cannot be clamped. 2 credits."),
    properties={"node": NODE_SCHEMA},
    required=("node",),
    fn=_clamp_zero,
    cost_key="clamp_zero",
    validate=_validate_single,
))

register(Tool(
    name="clamp_high",
    description=("Clamp one node to its maximum level and hold it, let the system settle from a "
                 "fresh fault state, and measure every node. Reveals edges that look absent when "
                 "the node is low. Target nodes cannot be clamped. 2 credits."),
    properties={"node": NODE_SCHEMA},
    required=("node",),
    fn=_clamp_high,
    cost_key="clamp_high",
    validate=_validate_single,
))

register(Tool(
    name="double",
    description=("Clamp two different nodes at once (each zero or high), settle from a fresh "
                 "fault state, and measure every node. One experiment. Tests combined effects "
                 "and redundancy. Target nodes cannot be clamped. 3 credits."),
    properties={"node_a": NODE_SCHEMA, "node_b": NODE_SCHEMA,
                "mode_a": MODE_SCHEMA, "mode_b": MODE_SCHEMA},
    required=("node_a", "node_b", "mode_a", "mode_b"),
    fn=_double,
    cost_key="double",
    validate=_validate_double,
))

register(Tool(
    name="time_series",
    description=("Clamp one node (zero or high) and follow every node over time from a fresh "
                 "fault state. Returns, per node, when it started to move (onset) and its total "
                 "change: the order of onsets separates direct targets from downstream ones. "
                 "Target nodes cannot be clamped. 4 credits."),
    properties={"node": NODE_SCHEMA, "mode": MODE_SCHEMA,
                "duration": {"type": "number", "minimum": TS_DURATION[0],
                             "maximum": TS_DURATION[1],
                             "description": "How long to follow the system. Default 10."}},
    required=("node", "mode"),
    fn=_time_series,
    cost_key="time_series",
    validate=_validate_time_series,
))

register(Tool(
    name="apply_intervention",
    description=("Apply your chosen intervention to the real system: from a fresh fault state, "
                 "hold the given clamps until it settles, then release them and let it settle "
                 "again. Reports the states before, with clamps held, and after release, and "
                 "whether it reached the target state and stayed there. Target nodes cannot be "
                 "clamped. 3 credits."),
    properties={"clamps": {
        "type": "array", "minItems": 1, "maxItems": MAX_INTERVENTION_SIZE,
        "items": {"type": "object",
                  "properties": {"node": NODE_SCHEMA, "mode": MODE_SCHEMA},
                  "required": ["node", "mode"], "additionalProperties": False},
    }},
    required=("clamps",),
    fn=_apply_intervention,
    cost_key="apply_intervention",
    validate=_validate_clamps,
))


def _register_belief_tools() -> None:
    """Free tools that read the posterior. Imported last to avoid a cycle with infer.py."""
    from gene_agent import infer

    def get_beliefs(state: State) -> dict[str, Any]:
        return infer.beliefs_summary(infer.posterior(state.history, state.n_nodes), state.history)

    def score_candidates(state: State) -> dict[str, Any]:
        ranked = infer.score_candidates(infer.posterior(state.history, state.n_nodes), state.rng,
                                        history=state.history)
        return {"candidates": ranked[:8],
                "note": "Higher score = more disagreement among networks still consistent with "
                        "the experiments, weighted toward paths into the target nodes, per credit."}

    def plan_intervention(state: State) -> dict[str, Any]:
        from gene_agent import plan
        ranked = plan.rank_interventions(infer.posterior(state.history, state.n_nodes), state.rng,
                                         history=state.history)
        state.phase = "planning"
        flipped = any(h.get("in_target_state_while_clamped") and h.get("clamps")
                      for h in state.history)
        if flipped:
            top = ranked[:5]
        else:
            # Confirm with real single clamps before spending apply credits on a pair.
            confirmable = [row for row in ranked
                           if len(row["clamps"]) == 1
                           and row.get("evidence") not in ("tested, no flip",
                                                           "clamp matches baseline")]
            top, seen = [], set()
            for row in confirmable + ranked:
                key = tuple((c["node"], c["mode"]) for c in row["clamps"])
                if key not in seen:
                    top.append(row)
                    seen.add(key)
                if len(top) == 5:
                    break
        return {
            "top": top,
            "note": ("Clamp sets already observed in the target state while held rank first "
                     "(evidence names the experiment). A clamp set whose apply_intervention "
                     "failed ranks last. Single clamps that match the measured baseline, and "
                     "clamps already tested without a flip, rank below untested candidates. "
                     "Until a clamp has flipped g0/g1, confirm the top untested single-clamp "
                     "entries with real clamp experiments. Apply only after a flip, unless "
                     "remaining credits only cover apply_intervention. Ranked by the share of "
                     "sampled networks that reach the target state and hold after release, then "
                     "by fewer clamps, then by margin (g1 - g0 after release)."),
        }

    def simulate_intervention(state: State, clamps: list[dict[str, str]]) -> Any:
        from gene_agent import plan
        chosen = {_idx(c["node"]): MODES[c["mode"]] for c in clamps}
        return plan.evaluate(infer.posterior(state.history, state.n_nodes), state.rng, chosen)

    register(Tool(
        name="get_beliefs",
        description=("Current beliefs about the network from experiments so far: the most likely "
                     "signed edges and the edges that are still uncertain. Free."),
        properties={},
        fn=get_beliefs,
    ))
    register(Tool(
        name="score_candidates",
        description=("Rank unused clamp experiments by how much they would reduce uncertainty "
                     "that matters for the intervention, per credit. Free. Use it to choose the "
                     "next experiment."),
        properties={},
        fn=score_candidates,
    ))
    register(Tool(
        name="plan_intervention",
        description=("Search single clamps and pairs on non-target nodes and return the top "
                     "interventions ranked by how often they reach the target state and hold "
                     "after release, across networks sampled from current beliefs. Free."),
        properties={},
        fn=plan_intervention,
    ))
    register(Tool(
        name="simulate_intervention",
        description=("Predict whether one intervention (1-2 clamps) would move the system to the "
                     "target state and hold after release, on networks sampled from current "
                     "beliefs. Free. Does not touch the real system."),
        properties={"clamps": {
            "type": "array", "minItems": 1, "maxItems": MAX_INTERVENTION_SIZE,
            "items": {"type": "object",
                      "properties": {"node": NODE_SCHEMA, "mode": MODE_SCHEMA},
                      "required": ["node", "mode"], "additionalProperties": False},
        }},
        required=("clamps",),
        fn=simulate_intervention,
        validate=_validate_clamps,
    ))


_register_belief_tools()
