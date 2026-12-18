"""Intervention planning under uncertainty: robust across sampled networks, transient-release test.

Candidates are single clamps and pairs on non-target nodes. Each is simulated on networks
drawn from the posterior (nominal parameters). Rank by the fraction that reach the target
basin and stay there after release, then by fewer clamps, then by mean (g1 - g0) after release.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from gene_agent import sim
from gene_agent.infer import sample_networks

N_SAMPLES = 20
MODES = (("zero", 0.0), ("high", sim.X_MAX))


def candidate_clamps(n: int = 12) -> list[dict[int, float]]:
    nodes = list(range(2, n))
    out: list[dict[int, float]] = []
    for j in nodes:
        for _, lvl in MODES:
            out.append({j: lvl})
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            for _, la in MODES:
                for _, lb in MODES:
                    out.append({nodes[a]: la, nodes[b]: lb})
    return out


def _label(clamps: dict[int, float]) -> list[dict[str, str]]:
    return [{"node": f"g{j}", "mode": "zero" if v == 0.0 else "high"} for j, v in clamps.items()]


def _in_target_rows(X: np.ndarray) -> np.ndarray:
    return (X[:, 1] > 2 * X[:, 0]) & ((X[:, 1] - X[:, 0]) > 6 * sim.SIGMA)


def _clamp_key(clamps: dict[int, float]) -> tuple[tuple[int, float], ...]:
    return tuple(sorted((int(j), 0.0 if float(v) == 0.0 else float(v))
                        for j, v in clamps.items()))


def _history_flags(history: list[dict[str, Any]] | None,
                   ) -> tuple[dict[tuple[tuple[int, float], ...], int],
                              set[tuple[tuple[int, float], ...]],
                              set[tuple[tuple[int, float], ...]]]:
    """Clamp sets observed in the target state, failed applies, and tests that did not flip."""
    observed: dict[tuple[tuple[int, float], ...], int] = {}
    failed: set[tuple[tuple[int, float], ...]] = set()
    missed: set[tuple[tuple[int, float], ...]] = set()
    for n, h in enumerate(history or [], start=1):
        raw = h.get("clamps") or {}
        if not raw:
            continue
        key = _clamp_key({int(j): float(v) for j, v in raw.items()})
        if h.get("kind") == "apply_intervention" and h.get("success") is False:
            failed.add(key)
            continue
        if h.get("kind") not in ("clamp_zero", "clamp_high", "double", "time_series"):
            continue
        flipped = h.get("in_target_state_while_clamped")
        if flipped is None:
            vals = h.get("values")
            flipped = vals is not None and sim.in_target(vals)
        if flipped:
            observed.setdefault(key, n)
        else:
            missed.add(key)
    missed -= set(observed)
    return observed, failed, missed


def _baseline_levels(history: list[dict[str, Any]] | None) -> np.ndarray | None:
    reads = [np.asarray(h["values"], float) for h in history or []
             if h.get("kind") == "measure" and h.get("values") is not None]
    if not reads:
        return None
    return np.mean(reads, axis=0)


def _idle_single(clamps: dict[int, float], baseline: np.ndarray | None) -> bool:
    """True when a single clamp holds the node near the level it already sits at."""
    if baseline is None or len(clamps) != 1:
        return False
    j, level = next(iter(clamps.items()))
    return abs(float(baseline[int(j)]) - float(level)) < 1.0


def _entry_key(entry: dict[str, Any]) -> tuple[tuple[int, float], ...]:
    return _clamp_key({int(c["node"][1:]): 0.0 if c["mode"] == "zero" else sim.X_MAX
                       for c in entry["clamps"]})


def rank_interventions(P: np.ndarray, rng: np.random.Generator,
                       k: int = N_SAMPLES,
                       history: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Rank interventions. Never empty: if nothing succeeds, margin still orders the list.

    Clamp sets whose exact clamps were already observed in the target state in `history`
    rank first (still reporting success_fraction). A failed apply_intervention ranks that
    same clamp set last, even if an earlier experiment had flipped the readout.
    """
    P = np.asarray(P, float)
    n = P.shape[0]
    cands = candidate_clamps(n)
    samples = sample_networks(P, rng, k)
    hits = np.zeros(len(cands))
    margin = np.zeros(len(cands))
    for W in samples:
        net = sim.nominal_network(W)
        x0 = sim.fault_state(net)
        X0 = np.repeat(x0[None, :], len(cands), axis=0)
        after = sim.steady_state_batch(net, X0, cands)
        released = sim.steady_state_batch(net, after, [None] * len(cands))
        hits += _in_target_rows(released)
        margin += released[:, 1] - released[:, 0]
    observed, failed, missed = _history_flags(history)
    baseline = _baseline_levels(history)
    ranked = []
    idle_keys: set[tuple[tuple[int, float], ...]] = set()
    for clamps, hit, mar in zip(cands, hits, margin):
        key = _clamp_key(clamps)
        row: dict[str, Any] = {
            "clamps": _label(clamps),
            "success_fraction": round(float(hit / k), 3),
            "margin": round(float(mar / k), 3),
        }
        if key in observed and key not in failed:
            row["evidence"] = f"observed in experiment {observed[key]}"
        elif key in missed:
            row["evidence"] = "tested, no flip"
        elif _idle_single(clamps, baseline):
            row["evidence"] = "clamp matches baseline"
            idle_keys.add(key)
        ranked.append(row)
    ranked.sort(key=lambda r: (-r["success_fraction"], len(r["clamps"]), -r["margin"]))
    if history:
        def _band(row: dict[str, Any]) -> int:
            key = _entry_key(row)
            if key in failed:
                return 3
            if key in observed:
                return 0
            if key in missed or key in idle_keys:
                return 2  # already tried, or the clamp would not move the node
            return 1
        ranked.sort(key=lambda r: (
            _band(r), -r["success_fraction"], len(r["clamps"]), -r["margin"],
        ))
    return ranked


def evaluate(P: np.ndarray, rng: np.random.Generator, clamps: dict[int, float],
             k: int = N_SAMPLES) -> dict[str, Any]:
    """Success fraction and margin of one clamp set across sampled networks."""
    samples = sample_networks(np.asarray(P, float), rng, k)
    wins = 0
    margins = []
    example = None
    for W in samples:
        net = sim.nominal_network(W)
        before = sim.fault_state(net)
        after = sim.steady_state(net, before, clamps)
        released = sim.steady_state(net, after)
        ok = bool(sim.in_target(released))
        wins += ok
        margins.append(float(released[1] - released[0]))
        if example is None or (ok and not example["held"]):
            example = {
                "before": [round(float(v), 2) for v in before],
                "after": [round(float(v), 2) for v in after],
                "released_after": [round(float(v), 2) for v in released],
                "held": ok,
            }
    return {
        "clamps": _label(clamps),
        "success_fraction": round(wins / k, 3),
        "margin": round(float(np.mean(margins)), 3),
        "n_networks": k,
        "example": example,
        "note": ("Predicted on networks sampled from the current beliefs, not the hidden system. "
                 "success_fraction is the share that reach the target state and stay there after "
                 "the clamps are released."),
    }
