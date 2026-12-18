"""Entrypoint: uv run python -m gene_agent.run [--seed N] [--model ID] [--max-turns N]."""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from gene_agent.agent import DEFAULT_MODEL, MAX_TURNS, run_agent
from gene_agent.log import EventLog
from gene_agent.tools import BUDGET, COST, State


def main(argv: list[str] | None = None) -> dict:
    load_dotenv()
    p = argparse.ArgumentParser(description="Run the autonomous-scientist agent once.")
    p.add_argument("--seed", type=int, default=int(os.getenv("SEED", "0")))
    p.add_argument("--model", default=os.getenv("AGENT_MODEL", DEFAULT_MODEL))
    p.add_argument("--max-turns", type=int, default=int(os.getenv("MAX_TURNS", str(MAX_TURNS))))
    p.add_argument("--credits", type=int, default=BUDGET)
    p.add_argument("--effort", default=os.getenv("AGENT_EFFORT", "medium"),
                   choices=["low", "medium", "high", "xhigh", "max"])
    a = p.parse_args(argv)

    state = State(seed=a.seed, credits=a.credits)
    log = EventLog()
    log.start(seed=a.seed, model=a.model, credits=a.credits, max_turns=a.max_turns,
              effort=a.effort, nodes=state.nodes, targets=list(state.targets), costs=COST)
    print(f"run {log.run_id}  seed={a.seed}  model={a.model}  credits={a.credits}  "
          f"max_turns={a.max_turns}  log={log.path}")

    summary = run_agent(state, log, model=a.model, max_turns=a.max_turns, effort=a.effort)
    print(f"\nstop={summary['stop']}  turns={summary['turns']}  steps={summary['steps']}  "
          f"credits_left={summary['credits_left']}  {summary['seconds']}s")
    if summary["report"]:
        print(f"report: {summary['report']}")
    return summary


if __name__ == "__main__":
    main()
