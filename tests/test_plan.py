"""Robust intervention ranking on sampled networks."""

import numpy as np

from gene_agent import plan
from gene_agent.tools import State, run_tool


def test_candidates_are_singles_and_pairs_on_non_targets():
    c = plan.candidate_clamps()
    assert len(c) == 20 + 4 * 45
    assert all(all(j >= 2 for j in clamps) and 1 <= len(clamps) <= 2 for clamps in c)


def test_plan_tools_are_free():
    s = State(seed=0)
    before = s.credits
    out = run_tool(s, "plan_intervention", {})
    assert not out.is_error and s.credits == before and s.phase == "planning"
    assert out.content["top"]
    sim_out = run_tool(s, "simulate_intervention",
                       {"clamps": [{"node": "g5", "mode": "zero"}]})
    assert not sim_out.is_error and "success_fraction" in sim_out.content
    bad = run_tool(s, "simulate_intervention", {"clamps": [{"node": "g0", "mode": "zero"}]})
    assert bad.is_error and s.credits == before
    assert np.isfinite(out.content["top"][0]["margin"])
