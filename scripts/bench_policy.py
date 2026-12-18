"""Controller benchmark: does following score_candidates beat a naive policy? (no LLM, no API)

    uv run python scripts/bench_policy.py [--seeds 6]

greedy: measure once, then always run score_candidates' top pick until credits run out.
naive:  measure once, then clamp_zero g2, g3, ... in order until credits run out.
Both spend the same 20-credit budget on the same hidden networks. Scores are display-only
ground truth (truth.py). The demo's thesis needs greedy f1_decision > naive f1_decision.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from gene_agent import infer
from gene_agent.tools import State, run_tool
from gene_agent.truth import f1_decision, f1_global, most_likely

R = {"rationale": "bench"}


def scores(s: State) -> tuple[float, float]:
    W = most_likely(infer.posterior(s.history, s.n_nodes), s.n_nodes)
    return f1_global(W, s.net.W), f1_decision(W, s.net.W)


def greedy(seed: int) -> tuple[State, list[str], float]:
    s = State(seed=seed)
    run_tool(s, "measure_steady_state", R)
    picks, t0 = [], time.perf_counter()
    while True:
        cands = run_tool(s, "score_candidates", {}).content["candidates"]
        top = next((c for c in cands if c["cost"] <= s.credits), None)
        if top is None:
            break
        run_tool(s, top["tool"], {**top["args"], **R})
        picks.append(f"{top['tool']}({','.join(str(v) for v in top['args'].values())})")
    return s, picks, time.perf_counter() - t0


def naive(seed: int) -> State:
    s = State(seed=seed)
    run_tool(s, "measure_steady_state", R)
    for j in range(2, s.n_nodes):
        if run_tool(s, "clamp_zero", {"node": f"g{j}", **R}).is_error:
            break
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=6)
    a = p.parse_args()
    g_all, n_all = [], []
    for seed in range(a.seeds):
        sg, picks, secs = greedy(seed)
        sn = naive(seed)
        g, n = scores(sg), scores(sn)
        g_all.append(g)
        n_all.append(n)
        print(f"seed {seed}: greedy {g[0]:.2f}/{g[1]:.2f}  naive {n[0]:.2f}/{n[1]:.2f}  "
              f"({secs:.1f}s)  {' '.join(picks)}")
    g, n = np.mean(g_all, 0), np.mean(n_all, 0)
    print(f"\nmean f1_global/f1_decision  greedy {g[0]:.2f}/{g[1]:.2f}  naive {n[0]:.2f}/{n[1]:.2f}")
    print("PASS" if g[1] > n[1] else "FAIL: greedy does not beat naive on f1_decision")


if __name__ == "__main__":
    main()
