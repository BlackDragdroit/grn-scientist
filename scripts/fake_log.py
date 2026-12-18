"""Write a realistic fake event log for the Streamlit UI. No LLM calls.

Posterior shape written here: dense nested lists of shape (12, 12, 3), matching
live agent logs. The UI also accepts compact rows [[i, j, p_act, p_rep, p_none], ...]
and None.

Usage:
    uv run python scripts/fake_log.py
    uv run python scripts/fake_log.py --live
    uv run python scripts/fake_log.py --out runs/fake-demo.jsonl
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gene_agent.log import EventLog

N = 12
PRIOR = (0.1, 0.1, 0.8)

# W[i, j] = effect of j on i. Toggle: g1 -| g0 and g0 -| g1, plus a few paths into them.
TRUE_EDGES: list[list[int]] = [
    [0, 1, -1],
    [1, 0, -1],
    [0, 2, 1],
    [2, 10, -1],
    [1, 11, -1],
    [11, 3, 1],
    [3, 6, -1],
    [6, 7, 1],
    [4, 8, 1],
    [5, 9, -1],
    [8, 4, 1],
    [10, 3, -1],
    [7, 5, 1],
    [9, 2, 1],
    [2, 11, 1],
    [4, 6, -1],
]

# Naive clamp-every-node baseline, short and cheap to plot.
BASELINE = [
    [0, 0.0, 0.0],
    [2, 0.08, 0.05],
    [4, 0.12, 0.10],
    [8, 0.18, 0.14],
    [12, 0.22, 0.18],
    [16, 0.27, 0.22],
    [20, 0.31, 0.25],
]


def sparse_posterior() -> np.ndarray:
    P = np.zeros((N, N, 3), dtype=float)
    P[:, :] = PRIOR
    for i in range(N):
        P[i, i] = (0.0, 0.0, 1.0)
    return P


def set_edge(P: np.ndarray, i: int, j: int, sign: int, conf: float = 0.96) -> None:
    rest = (1.0 - conf) / 2.0
    if sign > 0:
        P[i, j] = (conf, rest, rest)
    elif sign < 0:
        P[i, j] = (rest, conf, rest)
    else:
        P[i, j] = (rest, rest, conf)


def rounded(P: np.ndarray) -> list:
    return np.round(P, 3).tolist()


def fault_signals() -> list[float]:
    return [2.77, -0.02, 2.38, 2.21, 0.06, 0.01, 2.89, 2.90, 2.33, 0.53, 0.28, 2.36]


def target_held() -> list[float]:
    return [0.28, 3.51, 2.28, 0.04, 0.25, 1.91, 2.49, 2.72, 2.33, -0.13, 0.53, 2.24]


def target_clamped() -> list[float]:
    return [0.15, 3.28, 0.21, -0.17, 0.23, 2.02, 3.30, 3.15, 2.22, -0.13, 2.31, 0.11]


def named(values: list[float]) -> dict[str, float]:
    return {f"g{i}": values[i] for i in range(N)}


def build_steps() -> list[dict[str, Any]]:
    """Scripted discovery: measure, score, clamps, intervene, report."""
    P = sparse_posterior()
    steps: list[dict[str, Any]] = []

    def add(action: str, args: dict, cost: int, credits_left: int, reasoning: str,
            f1g: float | None, f1d: float | None, phase: str, result: Any,
            posterior: np.ndarray | None) -> None:
        steps.append({
            "action": action,
            "args": args,
            "cost": cost,
            "credits_left": credits_left,
            "reasoning": reasoning,
            "edge_posterior": None if posterior is None else rounded(posterior),
            "f1_global": f1g,
            "f1_decision": f1d,
            "phase": phase,
            "result": result,
        })

    add("measure_steady_state", {}, 1, 19,
        "Need a baseline before any clamp. Fault state should have g0 high and g1 low.",
        0.0, 0.0, "discovery",
        {"experiment": "measure_steady_state", "values": named(fault_signals())},
        P.copy())

    add("score_candidates", {}, 0, 19,
        "Rank clamps by disagreement among networks still consistent with the prior, "
        "weighted toward paths into g0/g1.",
        0.0, 0.0, "discovery",
        {"candidates": [
            {"tool": "clamp_high", "args": {"node": "g10"}, "cost": 2, "score": 0.60},
            {"tool": "clamp_zero", "args": {"node": "g11"}, "cost": 2, "score": 0.58},
        ]},
        P.copy())

    set_edge(P, 2, 10, -1)
    for i in range(N):
        if i != 2:
            set_edge(P, i, 10, 0, conf=0.96)
    add("clamp_high", {"node": "g10"}, 2, 17,
        "g10 may repress g2. If clamp_high(g10) drops g2, that edge is live.",
        0.125, 0.0, "discovery",
        {"experiment": "clamp_high(g10)",
         "values": named([2.95, 0.33, 0.02, 2.09, -0.05, 0.37, 2.84, 2.65, 1.89, 0.23, 3.81, 2.28]),
         "moved_vs_baseline": {"g2": -2.12}},
        P.copy())

    for i in range(N):
        if i != 3:
            set_edge(P, i, 3, 0, conf=0.96)
    add("clamp_zero", {"node": "g3"}, 2, 15,
        "g3 did not move g0/g1 last time we looked at scores; confirm it is off the switch.",
        0.125, 0.0, "discovery",
        {"experiment": "clamp_zero(g3)",
         "values": named([2.66, 0.12, 2.76, -0.03, 0.11, -0.09, 2.99, 2.90, 2.13, 0.08, 0.04, 2.30]),
         "moved_vs_baseline": {}},
        P.copy())

    set_edge(P, 2, 6, 0)  # leave prior-ish; actually apply a wrong peripheral guess later
    add("clamp_high", {"node": "g6"}, 2, 13,
        "g6 sits near the scored frontier. A high clamp tests whether it feeds the toggle.",
        0.125, 0.0, "discovery",
        {"experiment": "clamp_high(g6)",
         "values": named([2.52, 0.28, 2.88, 2.14, 0.09, 0.10, 4.24, 3.42, 2.00, -0.17, 0.33, 2.44]),
         "moved_vs_baseline": {}},
        P.copy())

    # Discover the useful lever: g11 represses g1, and g11 activates g0 (observed flip).
    set_edge(P, 0, 11, 1)
    set_edge(P, 1, 11, -1)
    set_edge(P, 2, 11, 1)
    set_edge(P, 5, 11, -1)
    set_edge(P, 10, 11, -1)
    # One confident false edge so the graph can show red as well as green.
    set_edge(P, 4, 11, 1)
    add("clamp_zero", {"node": "g11"}, 2, 11,
        "g11 may repress g1. If clamp_zero(g11) raises g1 and drops g0, that path is the lever.",
        0.273, 0.286, "discovery",
        {"experiment": "clamp_zero(g11)",
         "values": named([0.40, 3.57, 0.24, -0.04, 0.26, 1.87, 2.62, 2.50, 1.75, 0.13, 2.26, -0.37]),
         "moved_vs_baseline": {"g0": -2.35, "g1": 3.34, "g2": -1.91, "g3": -2.58,
                               "g5": 1.75, "g10": 1.89}},
        P.copy())

    add("simulate_intervention", {"clamps": [{"node": "g11", "mode": "zero"}]}, 0, 11,
        "Check clamp_zero(g11) on sampled networks before spending the intervention credits.",
        0.273, 0.286, "planning",
        {"success_fraction": 0.85, "clamps": [{"node": "g11", "mode": "zero"}]},
        P.copy())

    add("apply_intervention", {"clamps": [{"node": "g11", "mode": "zero"}]}, 3, 8,
        "Apply the lever that flipped the targets, then release and confirm the toggle holds.",
        0.273, 0.286, "intervention",
        {"intervention": "clamp_zero(g11)",
         "before": fault_signals(),
         "after": target_clamped(),
         "released_after": target_held(),
         "success": True,
         "note": "success = reached the target state and held after release."},
        P.copy())

    add("write_report",
        {"summary": "clamp_zero(g11) flipped the toggle and it held after release."},
        0, 8, "",
        0.273, 0.286, "intervention",
        {"ok": True, "credits_left": 8},
        P.copy())
    return steps


def write_fake_log(
    path: Path | str | None = None,
    live: bool = False,
    interval: float = 2.0,
) -> Path:
    log = EventLog(path=path, run_id=None if path is None else Path(path).stem)
    nodes = [f"g{i}" for i in range(N)]
    log.start(
        seed=0,
        model="fake",
        credits=20,
        max_turns=50,
        nodes=nodes,
        targets=["g0", "g1"],
        true_edges=TRUE_EDGES,
        baseline=BASELINE,
        costs={"measure": 1, "clamp_zero": 2, "clamp_high": 2,
               "double": 3, "time_series": 4, "apply_intervention": 3},
    )
    steps = build_steps()
    t0 = time.time()
    for i, fields in enumerate(steps, start=1):
        if live and i > 1:
            time.sleep(interval)
        log.step(step=i, turn=i, **fields)
        print(f"wrote step {i}/{len(steps)}  {fields['action']}  credits_left={fields['credits_left']}",
              flush=True)
    log.end(stop="done", turns=len(steps), steps=len(steps), credits_left=8,
            seconds=round(time.time() - t0, 1), model="fake",
            report="clamp_zero(g11) flipped the toggle and it held after release.")
    print(f"log={log.path}", flush=True)
    return log.path


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description="Write a fake GRN scientist event log.")
    p.add_argument("--live", action="store_true", help="write one step every --interval seconds")
    p.add_argument("--interval", type=float, default=2.0)
    p.add_argument("--out", type=Path, default=None, help="output JSONL path (default: runs/<id>.jsonl)")
    a = p.parse_args(argv)
    return write_fake_log(path=a.out, live=a.live, interval=a.interval)


if __name__ == "__main__":
    main()
