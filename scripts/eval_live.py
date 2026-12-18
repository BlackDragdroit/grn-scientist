"""Controller evaluation: real agent runs on several seeds, one summary line each.

    uv run python scripts/eval_live.py --seeds 1 2 5 7 [--model claude-sonnet-5-5]

Spends real API credits (one full run per seed, typically ~10 turns). Logs go to
runs/eval-<seed>.jsonl. Reports: did an applied intervention hold, credits used, turns,
seconds, final f1_global / f1_decision, and which tools the agent used.
"""

from __future__ import annotations

import argparse
from collections import Counter

from dotenv import load_dotenv

from gene_agent.agent import run_agent
from gene_agent.log import EventLog
from gene_agent.run import naive_baseline, true_edges
from gene_agent.tools import BUDGET, State


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 5, 7])
    p.add_argument("--model", default=None)
    a = p.parse_args()
    held_total = 0
    for seed in a.seeds:
        state = State(seed=seed)
        log = EventLog(f"runs/eval-{seed}.jsonl", run_id=f"eval-{seed}")
        log.start(seed=seed, model=a.model, credits=state.credits, nodes=state.nodes,
                  targets=list(state.targets), true_edges=true_edges(state.net.W),
                  baseline=naive_baseline(seed, state.credits))
        summary = run_agent(state, log, model=a.model, echo=False)
        steps = log.steps
        applied = [s for s in steps if s["action"] == "apply_intervention"
                   and isinstance(s["result"], dict)]
        held = any(s["result"].get("success") for s in applied)
        held_total += held
        last = steps[-1] if steps else {}
        tools = Counter(s["action"] for s in steps)
        print(f"seed {seed}: held={held} applies={len(applied)} "
              f"credits_used={BUDGET - state.credits} turns={summary['turns']} "
              f"{summary['seconds']}s stop={summary['stop']} "
              f"f1g={last.get('f1_global')} f1d={last.get('f1_decision')} tools={dict(tools)}")
    print(f"\nintervention held on {held_total}/{len(a.seeds)} seeds")


if __name__ == "__main__":
    main()
