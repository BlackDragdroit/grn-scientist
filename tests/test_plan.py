"""Robust intervention ranking on sampled networks."""

import numpy as np
import pytest

from gene_agent import infer, plan, sim
from gene_agent.tools import COST, State, run_tool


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


def _discover_naive(seed: int, budget: int = 16) -> State:
    """Measure once, then clamp_zero g2, g3, ... until `budget` credits are spent."""
    s = State(seed=seed)
    start = s.credits
    run_tool(s, "measure_steady_state", {"rationale": "baseline"})
    for j in range(2, s.n_nodes):
        spent = start - s.credits
        if spent + COST["clamp_zero"] > budget:
            break
        if run_tool(s, "clamp_zero", {"node": f"g{j}", "rationale": "naive"}).is_error:
            break
    return s


def test_observed_flip_ranks_first_with_evidence():
    s = _discover_naive(0)
    flips = [h for h in s.history if h.get("in_target_state_while_clamped")]
    if not flips:
        pytest.skip("seed 0 naive discovery did not observe a flip")
    P = infer.posterior(s.history, s.n_nodes)
    ranked = plan.rank_interventions(P, np.random.default_rng(0), history=s.history)
    top = ranked[0]
    assert top.get("evidence", "").startswith("observed in experiment ")
    assert "success_fraction" in top
    observed = {frozenset((int(j), float(v)) for j, v in h["clamps"].items())
                for h in flips}
    got = frozenset((int(c["node"][1:]), 0.0 if c["mode"] == "zero" else sim.X_MAX)
                    for c in top["clamps"])
    assert got in observed


def test_tested_clamp_without_a_flip_ranks_below_untested():
    s = State(seed=0)
    miss = next(j for j in range(2, 12)
                if not sim.intervene(s.net, {j: 0.0})["success"])
    run_tool(s, "clamp_zero", {"node": f"g{miss}", "rationale": "test"})
    P = infer.posterior(s.history, s.n_nodes)
    ranked = plan.rank_interventions(P, np.random.default_rng(0), history=s.history)
    missed = {"clamps": [{"node": f"g{miss}", "mode": "zero"}]}
    idx = next(i for i, row in enumerate(ranked) if row["clamps"] == missed["clamps"])
    assert ranked[idx].get("evidence") == "tested, no flip"
    assert any(row.get("evidence") != "tested, no flip" for row in ranked[:idx])


def test_idle_baseline_clamp_ranks_below_a_clamp_that_moves_the_node():
    s = State(seed=9)
    run_tool(s, "measure_steady_state", {"rationale": "baseline"})
    # Seed 9's only single lever is clamp_high(g10); g10 starts low, so clamp_zero is idle.
    base = s.history[0]["values"]
    assert float(base[10]) < 1.0
    P = infer.posterior(s.history, s.n_nodes)
    ranked = plan.rank_interventions(P, np.random.default_rng(0), history=s.history)
    singles = [row for row in ranked if len(row["clamps"]) == 1]
    zero_i = next(i for i, row in enumerate(singles)
                  if row["clamps"] == [{"node": "g10", "mode": "zero"}])
    high_i = next(i for i, row in enumerate(singles)
                  if row["clamps"] == [{"node": "g10", "mode": "high"}])
    assert high_i < zero_i
    assert singles[zero_i].get("evidence") == "clamp matches baseline"


def test_seed9_plan_surfaces_g10_high_after_missed_discovery():
    # Same discovery misses as the failed live eval: planner must still offer the one lever.
    s = State(seed=9)
    run_tool(s, "measure_steady_state", {"rationale": "baseline"})
    for action, node in (("clamp_high", "g3"), ("clamp_zero", "g5"), ("clamp_zero", "g6"),
                         ("clamp_zero", "g7"), ("clamp_zero", "g11")):
        out = run_tool(s, action, {"node": node, "rationale": "discovery miss"})
        assert not out.is_error
        assert out.content["in_target_state_while_clamped"] is False
    plan_out = run_tool(s, "plan_intervention", {"rationale": "confirm remaining levers"})
    assert not plan_out.is_error
    top = plan_out.content["top"]
    assert any(row["clamps"] == [{"node": "g10", "mode": "high"}] for row in top)
    assert not any(row["clamps"] == [{"node": "g10", "mode": "zero"}] for row in top)


def test_failed_apply_ranks_last_and_is_not_recommended():
    s = State(seed=0)
    fail = next(j for j in range(2, 12)
                if not sim.intervene(s.net, {j: 0.0})["success"])
    run_tool(s, "apply_intervention",
             {"clamps": [{"node": f"g{fail}", "mode": "zero"}], "rationale": "probe"})
    P = infer.posterior(s.history, s.n_nodes)
    ranked = plan.rank_interventions(P, np.random.default_rng(0), history=s.history)
    last = ranked[-1]
    assert last["clamps"] == [{"node": f"g{fail}", "mode": "zero"}]
    plan_out = run_tool(s, "plan_intervention", {"rationale": "after failed apply"})
    assert plan_out.content["top"][0]["clamps"] != last["clamps"]


def test_naive_plan_holds_on_most_seeds():
    held = []
    details = []
    for seed in range(8):
        s = _discover_naive(seed)
        plan_out = run_tool(s, "plan_intervention", {"rationale": "use observed flips"})
        top = plan_out.content["top"][0]
        applied = run_tool(s, "apply_intervention",
                           {"clamps": top["clamps"], "rationale": "apply top plan"})
        ok = bool(applied.content["success"])
        held.append(ok)
        details.append((seed, top["clamps"], top.get("evidence"), ok,
                        [h.get("in_target_state_while_clamped") for h in s.history]))
    assert sum(held) >= 6, f"held {sum(held)}/8: {details}"
