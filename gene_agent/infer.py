"""Posterior over network structure: P[i, j] = [p_act, p_rep, p_none], plus score_candidates.

The LLM never sees this module's arithmetic. posterior() is a pure function of state.history.
SIGMA is imported from sim (single source). Sampled networks use sim.nominal_network.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gene_agent import sim
from gene_agent.tools import COST, N_NODES

PRIOR = (0.1, 0.1, 0.8)  # p_act, p_rep, p_none
FLOOR = 0.02
# Nominal Hill occupancy used only to predict the *direction and scale* of a clamp.
_HILL_K = 1.0
_HILL_N = 2.0
_GAIN = 2.0          # occupancy change -> expected level change
_MIN_DOCC = 0.08     # skip a clamp that barely changes the source occupancy
N_CANDIDATE_NODES = range(2, N_NODES)


def _hill_act(x: np.ndarray | float) -> np.ndarray | float:
    x = np.maximum(x, 0.0)
    return x ** _HILL_N / (_HILL_K ** _HILL_N + x ** _HILL_N)


def _as_values(h: dict[str, Any]) -> np.ndarray:
    return np.asarray(h["values"], float)


def _early_responders(onset: dict[str, Any]) -> set[int]:
    """Nodes whose onset is within 0.5 of the earliest responder. The clamped node (onset 0) is excluded."""
    movers = {int(name[1:]): float(t) for name, t in onset.items() if t is not None and float(t) > 0}
    if not movers:
        return set()
    t0 = min(movers.values())
    return {i for i, t in movers.items() if t <= t0 + 0.5}


def _mediated(P: np.ndarray, i: int, early: set[int], n: int) -> bool:
    """True if some earlier responder k has a live edge hypothesis onto i."""
    for k in early:
        if k != i and k < n and P[i, k, 2] < 0.7:
            return True
    return False


def _baseline(history: list[dict[str, Any]]) -> tuple[np.ndarray | None, int]:
    reads = [_as_values(h) for h in history if h.get("kind") == "measure"]
    if not reads:
        return None, 0
    return np.mean(reads, axis=0), len(reads)


def _floor_norm(row: np.ndarray) -> np.ndarray:
    out = np.asarray(row, float)
    s = out.sum()
    out = out / s if s > 0 else np.array(PRIOR, float)
    # Clip-and-renormalise can drop a channel back under FLOOR; iterate until it sticks.
    for _ in range(8):
        out = np.maximum(out, FLOOR)
        out = out / out.sum()
        if np.all(out >= FLOOR - 1e-15):
            break
    return out


def _update_row(row: np.ndarray, obs: float, pred: np.ndarray, sd: float) -> np.ndarray:
    like = np.exp(-0.5 * ((obs - pred) / sd) ** 2)
    return _floor_norm(row * like)


def _favor_none(row: np.ndarray) -> np.ndarray:
    """Onset lag: the response is real but a direct edge is the weaker explanation.

    Clamp updates can already sit near the floor on 'none'; the likelihood has to be
    strong enough that a late, mediated response actually revises that edge.
    """
    return _floor_norm(row * np.array([FLOOR, FLOOR, 1.0]))


def posterior(history: list[dict[str, Any]], n: int = N_NODES) -> np.ndarray:
    """P[i, j] = [p_act, p_rep, p_none] from experiment history. Diagonal is 'none'."""
    P = np.broadcast_to(np.asarray(PRIOR, float), (n, n, 3)).copy()
    base, k = _baseline(history)
    base_sd = sim.SIGMA / np.sqrt(k) if k else sim.SIGMA

    for h in history:
        clamps = {int(j): float(v) for j, v in (h.get("clamps") or {}).items()}
        if not clamps:
            continue
        x = _as_values(h)
        if h.get("kind") == "time_series" and h.get("pre") is not None:
            b = np.asarray(h["pre"], float)
            sd = float(np.hypot(h.get("values_sd", sim.SIGMA), sim.SIGMA))
        else:
            if base is None:
                continue
            b = base
            sd = float(np.hypot(h.get("values_sd", sim.SIGMA), base_sd))

        held = set(clamps)
        onset = h.get("onset") if h.get("kind") == "time_series" else None
        early = _early_responders(onset) if onset else None
        for j, level in clamps.items():
            if j >= n:
                continue
            d_act = float(_hill_act(level) - _hill_act(b[j]))
            d_rep = -d_act  # repressor occupancy is 1 - activator occupancy
            if max(abs(d_act), abs(d_rep)) < _MIN_DOCC:
                continue
            pred = np.array([_GAIN * d_act, _GAIN * d_rep, 0.0])
            for i in range(n):
                if i == j or i in held:
                    continue
                onset_i = None if onset is None else onset.get(f"g{i}")
                late = (early is not None and onset_i is not None
                        and float(onset_i) > 0 and i not in early)
                if late and _mediated(P, i, early, n):
                    # Late responder an earlier mover could explain: do not treat the
                    # steady change as a direct edge; shift belief toward none.
                    P[i, j] = _favor_none(P[i, j])
                    continue
                P[i, j] = _update_row(P[i, j], float(x[i] - b[i]), pred, sd)

    for i in range(n):
        P[i, i] = (0.0, 0.0, 1.0)
    return P


def sample_networks(P: np.ndarray, rng: np.random.Generator, k: int) -> np.ndarray:
    """k signed networks, each edge drawn independently from its posterior row."""
    P = np.asarray(P, float)
    n = P.shape[0]
    u = rng.random((k, n, n))
    c0 = P[:, :, 0]
    c1 = c0 + P[:, :, 1]
    W = np.where(u < c0, 1, np.where(u < c1, -1, 0)).astype(int)
    idx = np.arange(n)
    W[:, idx, idx] = 0
    return W


def _entropy(row: np.ndarray) -> float:
    p = np.clip(row, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


def _reach_targets(W: np.ndarray, targets: tuple[int, ...] = (0, 1)) -> set[int]:
    """Nodes that have a directed path into a target (or are a target)."""
    found = set(targets)
    frontier = list(found)
    while frontier:
        i = frontier.pop()
        for j in np.nonzero(W[i])[0]:
            if int(j) not in found:
                found.add(int(j))
                frontier.append(int(j))
    return found


def _candidate_list() -> list[dict[str, Any]]:
    out = []
    for j in N_CANDIDATE_NODES:
        name = f"g{j}"
        out.append({"tool": "clamp_zero", "args": {"node": name}, "cost": COST["clamp_zero"],
                    "clamps": {j: 0.0}})
        out.append({"tool": "clamp_high", "args": {"node": name}, "cost": COST["clamp_high"],
                    "clamps": {j: sim.X_MAX}})
    return out


def _most_likely_local(P: np.ndarray) -> np.ndarray:
    signs = np.array([1, -1, 0])
    W = signs[np.asarray(P).argmax(-1)].astype(int)
    np.fill_diagonal(W, 0)
    return W


def _reach_fraction(samples: np.ndarray) -> np.ndarray:
    """For each node, the fraction of sampled networks where it has a path into g0/g1."""
    k, n, _ = samples.shape
    frac = np.zeros(n)
    for W in samples:
        frac[list(_reach_targets(W))] += 1.0
    return frac / k


def score_candidates(P: np.ndarray, rng: np.random.Generator, k: int = 10,
                     history: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Rank experiments by how much the predicted decision (g0/g1, and whether the system
    flips) disagrees across sampled networks, weighted toward nodes that can reach the
    targets, divided by cost. Exact repeats of an experiment already in history are discounted.
    """
    P = np.asarray(P, float)
    n = P.shape[0]
    samples = sample_networks(P, rng, k)
    reach = _reach_fraction(samples)
    cands = _candidate_list()
    clamp_sets = [c["clamps"] for c in cands]

    preds = np.zeros((k, len(cands), n))
    flips = np.zeros((k, len(cands)))
    for s, W in enumerate(samples):
        net = sim.nominal_network(W)
        x0 = sim.fault_state(net)
        X0 = np.repeat(x0[None, :], len(cands), axis=0)
        after = sim.steady_state_batch(net, X0, clamp_sets)
        released = sim.steady_state_batch(net, after, [None] * len(cands))
        preds[s] = released
        flips[s] = ((released[:, 1] > 2 * released[:, 0])
                    & ((released[:, 1] - released[:, 0]) > 6 * sim.SIGMA))

    # Decision spread: g0/g1 after release, plus disagreement on whether the system flipped.
    decision = preds[:, :, [0, 1]].std(axis=0).mean(axis=1) + 2.0 * flips.std(axis=0)

    base, _ = _baseline(history or [])
    probed: set[int] = set()
    seen: set[tuple[str, str]] = set()
    for h in history or []:
        clamps = h.get("clamps") or {}
        if len(clamps) == 1 and h.get("kind") in ("clamp_zero", "clamp_high", "time_series"):
            j = next(iter(clamps))
            probed.add(int(j))
            seen.add((h["kind"], f"g{int(j)}"))

    ranked = []
    for c, dec in zip(cands, decision):
        j = int(c["args"]["node"][1:])
        # Edges out of j that land on a node which can reach the targets, weighted by uncertainty.
        info = 0.0
        for i in range(n):
            if i == j:
                continue
            info += _entropy(P[i, j]) * (0.15 + float(reach[i]))
        rel = 0.2 + float(reach[j])
        # Prefer the clamp direction that actually moves j from the measured baseline.
        move = 1.0
        if base is not None:
            level = 0.0 if c["tool"] == "clamp_zero" else sim.X_MAX
            move = 0.15 + abs(float(_hill_act(level) - _hill_act(base[j])))
        novelty = 1.35 if j not in probed else 0.7
        raw = float((0.55 * info + dec) * rel * move * novelty / c["cost"])
        score = raw * (0.25 if (c["tool"], c["args"]["node"]) in seen else 1.0)
        ranked.append({"tool": c["tool"], "args": c["args"], "cost": c["cost"],
                       "score": round(score, 4), "_unit": raw * c["cost"]})

    # Offer a time series once a steady clamp of that source moved 2+ nodes: onset
    # order is what separates a direct edge from an indirect path. Score with the
    # same spread/relevance logic as the matching clamp, divided by cost 4.
    moved_counts, moved_mode = _moved_info(history or [])
    unit_of = {(r["tool"], r["args"]["node"]): r["_unit"] for r in ranked}
    n_clamps = sum(h.get("kind") in ("clamp_zero", "clamp_high") for h in history or [])
    for node, count in moved_counts.items():
        if count < 2 or ("time_series", node) in seen:
            continue
        mode = moved_mode[node]
        clamp_tool = "clamp_zero" if mode == "zero" else "clamp_high"
        unit = float(unit_of.get((clamp_tool, node), 0.0))
        # After the clamp, remaining value is the unresolved direct/indirect split.
        # Stay behind fresh clamps until several sources have been tried, then a
        # high-mover follow-up can beat leftover low-value clamps.
        split = (1.8 + 0.55 * count) if n_clamps >= 6 else (0.15 + 0.05 * count)
        score = (unit * split) / COST["time_series"]
        ranked.append({"tool": "time_series", "args": {"node": node, "mode": mode},
                       "cost": COST["time_series"], "score": round(score, 4)})
    for r in ranked:
        r.pop("_unit", None)
    ranked.sort(key=lambda r: r["score"], reverse=True)
    return ranked


def _moved_info(history: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, str]]:
    base, _ = _baseline(history)
    if base is None:
        return {}, {}
    counts: dict[str, int] = {}
    modes: dict[str, str] = {}
    for h in history:
        if h.get("kind") not in ("clamp_zero", "clamp_high"):
            continue
        clamps = h.get("clamps") or {}
        if len(clamps) != 1:
            continue
        j = int(next(iter(clamps)))
        name = f"g{j}"
        x = _as_values(h)
        moved = int(np.sum(np.abs(x - base) > 3 * sim.SIGMA) - (abs(x[j] - base[j]) > 3 * sim.SIGMA))
        if moved >= counts.get(name, -1):
            counts[name] = moved
            modes[name] = "zero" if h.get("kind") == "clamp_zero" else "high"
    return counts, modes


def beliefs_summary(P: np.ndarray, history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Compact view of the posterior for the agent: likely edges + remaining uncertainty."""
    P = np.asarray(P, float)
    n = P.shape[0]
    W = _most_likely_local(P)
    edges = []
    uncertain = []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sign = int(W[i, j])
            if sign:
                edges.append({"from": f"g{j}", "to": f"g{i}",
                              "sign": "activates" if sign > 0 else "represses",
                              "p": round(float(P[i, j, 0 if sign > 0 else 1]), 2)})
            elif P[i, j, 2] < 0.7:
                uncertain.append({"from": f"g{j}", "to": f"g{i}",
                                  "p_act": round(float(P[i, j, 0]), 2),
                                  "p_rep": round(float(P[i, j, 1]), 2)})
    edges.sort(key=lambda e: -e["p"])
    uncertain.sort(key=lambda e: -(e["p_act"] + e["p_rep"]))
    return {
        "n_experiments": 0 if history is None else len(history),
        "most_likely_edges": edges[:24],
        "uncertain_edges": uncertain[:12],
        "note": "Edges the current experiments support. Uncertain edges still have live alternatives.",
    }
