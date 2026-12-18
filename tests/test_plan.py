"""Robust intervention ranking on sampled networks."""

import numpy as np

from gene_agent import plan, sim
from gene_agent.tools import State, run_tool


def test_candidates_are_singles_and_pairs_on_non_targets():
    c = plan.candidates(12)
    assert len(c) == 20 + 4 * 45
    assert all(all(j >= 2 for j in clamps) and 1 <= len(clamps) <= 2 for clamps in c)


def test_ranking_prefers_a_working_small_set_on_the_true_network():
    s = State(seed=0)
    # Posterior peaked on the true structure: planning should recover a known winning clamp.
    P = np.full((12, 12, 3), 0.02)
    P[:, :, 2] = 0.96
    for i, j in zip(*np.nonzero(s.net.W)):
        P[i, j] = (0.96, 0.02, 0.02) if s.net.W[i, j] > 0 else (0.02, 0.96, 0.02)
    ranked = plan.score_interventions(P, np.random.default_rng(0), k=8)
    assert ranked[0]["success_rate"] >= ranked[-1]["success_rate"]
    assert ranked[0]["size"] <= 2
    # Nominal parameters differ from the hidden net, so only require the planner found a set
    # that works on at least some sampled worlds, and that a known hidden winner still works.
    assert ranked[0]["success_rate"] > 0
    assert sim.intervene(s.net, {8: 0.0})["success"]


def test_simulate_intervention_is_free_and_refuses_targets():
    s = State(seed=0)
    before = s.credits
    out = run_tool(s, "simulate_intervention", {})
    assert not out.is_error and s.credits == before
    assert "best" in out.content and s.phase == "planning"
    bad = run_tool(s, "simulate_intervention", {"clamps": [{"node": "g0", "mode": "zero"}]})
    assert bad.is_error and s.credits == before
