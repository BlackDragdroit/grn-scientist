"""Entrypoint: uv run python -m gene_agent.run [--seed N] [--model ID] [--max-turns N] [--pace S]."""

from __future__ import annotations

import argparse
import os
from typing import Any

from dotenv import load_dotenv

from gene_agent.agent import DEFAULT_MODEL, MAX_TURNS, run_agent
from gene_agent.infer import posterior
from gene_agent.log import EventLog
from gene_agent.tools import BUDGET, COST, State, run_tool
from gene_agent.truth import f1_decision, f1_global, most_likely


def true_edges(W: Any) -> list[list[int]]:
    """Signed edges from W[i, j] = effect of j on i. Display only."""
    n = W.shape[0]
    return [[int(i), int(j), int(W[i, j])]
            for i in range(n) for j in range(n)
            if i != j and int(W[i, j]) != 0]


def naive_baseline(seed: int, credits: int) -> list[list[float]]:
    """Naive policy for the UI race line: measure once, then clamp_zero g2, g3, ... until broke.

    Runs on a fresh State with the same seed so the agent's rng and history stay untouched.
    Returns [[credits_spent, f1_global, f1_decision], ...]. Display only; never sent to the model.
    """
    s = State(seed=seed, credits=credits)
    start = s.credits
    points: list[list[float]] = []
    why = {"rationale": "naive baseline"}

    def snap() -> None:
        P = posterior(s.history, s.n_nodes)
        W_est = most_likely(P, s.n_nodes)
        points.append([
            start - s.credits,
            round(f1_global(W_est, s.net.W), 3),
            round(f1_decision(W_est, s.net.W), 3),
        ])

    run_tool(s, "measure_steady_state", why)
    snap()
    for j in range(2, s.n_nodes):
        if run_tool(s, "clamp_zero", {"node": f"g{j}", **why}).is_error:
            break
        snap()
    return points


def main(argv: list[str] | None = None) -> dict:
    load_dotenv()
    p = argparse.ArgumentParser(description="Run the autonomous-scientist agent once.")
    p.add_argument("--seed", type=int, default=int(os.getenv("SEED", "0")))
    p.add_argument("--model", default=os.getenv("AGENT_MODEL", DEFAULT_MODEL))
    p.add_argument("--max-turns", type=int, default=int(os.getenv("MAX_TURNS", str(MAX_TURNS))))
    p.add_argument("--credits", type=int, default=BUDGET)
    p.add_argument("--effort", default=os.getenv("AGENT_EFFORT", "medium"),
                   choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--pace", type=float, default=0.0,
                   help="Seconds to pause after each logged step, for the projector. Default 0.")
    a = p.parse_args(argv)

    state = State(seed=a.seed, credits=a.credits)
    log = EventLog()
    # true_edges and baseline are UI-only. They go in the log, never into run_agent / the model.
    log.start(seed=a.seed, model=a.model, credits=a.credits, max_turns=a.max_turns,
              effort=a.effort, nodes=state.nodes, targets=list(state.targets), costs=COST,
              true_edges=true_edges(state.net.W),
              baseline=naive_baseline(a.seed, a.credits))
    print(f"run {log.run_id}  seed={a.seed}  model={a.model}  credits={a.credits}  "
          f"max_turns={a.max_turns}  log={log.path}")

    summary = run_agent(state, log, model=a.model, max_turns=a.max_turns, effort=a.effort,
                        pace=a.pace)
    pace_note = ""
    if summary.get("pace_seconds"):
        pace_note = f"  pace={summary['pace_seconds']}s"
    print(f"\nstop={summary['stop']}  turns={summary['turns']}  steps={summary['steps']}  "
          f"credits_left={summary['credits_left']}  {summary['seconds']}s{pace_note}")
    if summary["report"]:
        print(f"report: {summary['report']}")
    return summary


if __name__ == "__main__":
    main()
