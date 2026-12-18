"""Acceptance contract for gene_agent/plan.py (controller-owned).

Skipped until plan.py defines rank_interventions. Run: uv run pytest tests/acceptance -q

Interface under test:
    candidate_clamps() -> list[dict[int, float]]     all singles and pairs on non-target nodes
    rank_interventions(P, rng, k=20) -> list[dict]   best first; each has
        clamps: [{"node": "g3", "mode": "zero"|"high"}, ...]  (1-2 entries)
        success_fraction: float in [0, 1]   share of sampled networks that reach the target
                                            state and stay there after release
        margin: float                       mean (g1 - g0) after release over the samples
    Sorted by success_fraction desc, then fewer clamps, then margin desc. Never empty:
    if nothing succeeds in any sample, the margin ranking is the fallback.
Free tools: plan_intervention() (top <= 5) and simulate_intervention(clamps).
Sampled networks use sim.nominal_network, as infer.py does.
"""

import json
import time

import numpy as np
import pytest

from gene_agent import infer, sim, tools
from gene_agent.tools import State, run_tool

plan = pytest.importorskip("gene_agent.plan")
if not hasattr(plan, "rank_interventions"):
    pytest.skip("plan.py not implemented yet", allow_module_level=True)

N = 12
F = infer.FLOOR


def oracle_posterior(W):
    """Posterior that is as sure of the true structure as the floor allows."""
    P = np.tile([F, F, 1 - 2 * F], (N, N, 1))
    P[W == 1] = [1 - 2 * F, F, F]
    P[W == -1] = [F, 1 - 2 * F, F]
    for i in range(N):
        P[i, i] = (0.0, 0.0, 1.0)
    return P


def _to_clamps(entry):
    return {int(c["node"][1:]): sim.X_MAX if c["mode"] == "high" else 0.0
            for c in entry["clamps"]}


def test_candidates_are_singles_and_pairs_off_target():
    c = plan.candidate_clamps()
    assert len(c) == 20 + 180
    assert all(1 <= len(x) <= 2 and not ({0, 1} & set(x)) for x in c)


def test_ranking_shape_and_order():
    P = infer.posterior([], N)
    out = plan.rank_interventions(P, np.random.default_rng(0), k=5)
    assert out, "never empty"
    for e in out[:10]:
        assert 1 <= len(e["clamps"]) <= 2
        assert 0.0 <= e["success_fraction"] <= 1.0 and np.isfinite(e["margin"])
        assert not any(c["node"] in ("g0", "g1") for c in e["clamps"])
    keys = [(-e["success_fraction"], len(e["clamps"]), -e["margin"]) for e in out]
    assert keys == sorted(keys)


def test_oracle_plan_works_on_the_hidden_network():
    """Knowing the true structure (default parameters) must usually give a working plan."""
    worked = []
    for seed in range(8):
        net = State(seed=seed).net
        top = plan.rank_interventions(oracle_posterior(net.W), np.random.default_rng(seed), k=10)[0]
        worked.append(sim.intervene(net, _to_clamps(top))["success"])
    assert sum(worked) >= 5, f"oracle plan worked on {sum(worked)}/8 seeds: {worked}"


def test_fast_enough():
    P = infer.posterior([], N)
    t0 = time.perf_counter()
    plan.rank_interventions(P, np.random.default_rng(0), k=20)
    assert time.perf_counter() - t0 < 15.0


def test_plan_tools_are_free_and_compact():
    s = State(seed=0)
    out = run_tool(s, "plan_intervention", {})
    assert not out.is_error, out.content
    assert len(json.dumps(out.content)) < 2000
    sim_out = run_tool(s, "simulate_intervention",
                       {"clamps": [{"node": "g5", "mode": "zero"}]})
    assert not sim_out.is_error and 0.0 <= sim_out.content["success_fraction"] <= 1.0
    assert s.credits == tools.BUDGET and not s.history


@pytest.mark.parametrize("clamps", [
    [{"node": "g0", "mode": "zero"}],
    [{"node": f"g{i}", "mode": "zero"} for i in (3, 4, 5)],
])
def test_simulate_intervention_refuses_like_apply(clamps):
    s = State(seed=0)
    out = run_tool(s, "simulate_intervention", {"clamps": clamps})
    assert out.is_error and s.credits == tools.BUDGET
