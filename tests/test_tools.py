"""Experiment tools on the hidden network: charging, refusals, compact results, history."""

import json

import numpy as np
import pytest

from gene_agent import sim, tools
from gene_agent.tools import BUDGET, COST, State, run_tool, tool_schemas


@pytest.fixture
def state():
    return State(seed=0)


FREE_TOOLS = ("get_beliefs", "score_candidates", "plan_intervention",
              "simulate_intervention", "list_nodes", "write_report")


def test_free_tools_require_rationale_in_schema():
    by_name = {t["name"]: t for t in tool_schemas()}
    for name in FREE_TOOLS:
        required = by_name[name]["input_schema"]["required"]
        assert "rationale" in required, name
        assert "rationale" in by_name[name]["input_schema"]["properties"]


def test_net_is_fixed_by_the_seed_alone():
    a = State(seed=0)
    a.rng.random()
    tools._NETWORKS.clear()
    b = State(seed=0)
    assert np.array_equal(a.net.W, b.net.W) and np.allclose(a.net.K, b.net.K)
    assert State(seed=0).rng.random() == b.rng.random()


@pytest.mark.parametrize("name,args", [
    ("clamp_zero", {"node": "g0"}),
    ("clamp_high", {"node": "g1"}),
    ("double", {"node_a": "g3", "node_b": "g1", "mode_a": "zero", "mode_b": "high"}),
    ("time_series", {"node": "g0", "mode": "zero"}),
    ("apply_intervention", {"clamps": [{"node": "g0", "mode": "zero"}]}),
])
def test_target_nodes_cannot_be_clamped_and_cost_nothing(state, name, args):
    out = run_tool(state, name, args)
    assert out.is_error and "target node" in out.content and out.cost == 0
    assert state.credits == BUDGET and not state.history


@pytest.mark.parametrize("name,args", [
    ("double", {"node_a": "g3", "node_b": "g3", "mode_a": "zero", "mode_b": "high"}),
    ("double", {"node_a": "g3", "node_b": "g4", "mode_a": "off", "mode_b": "high"}),
    ("time_series", {"node": "g3", "mode": "zero", "duration": 500}),
    ("apply_intervention", {"clamps": []}),
    ("apply_intervention", {"clamps": [{"node": "g99", "mode": "zero"}]}),
    ("apply_intervention", {"clamps": [{"node": "g3", "mode": "zero"},
                                       {"node": "g3", "mode": "high"}]}),
])
def test_bad_arguments_are_refused_free(state, name, args):
    out = run_tool(state, name, args)
    assert out.is_error and isinstance(out.content, str) and state.credits == BUDGET


def test_measure_then_clamp_reports_moves_and_history(state):
    m = run_tool(state, "measure_steady_state", {})
    assert m.cost == COST["measure"] and len(m.content["values"]) == 12
    f = sim.fault_state(state.net)
    j = next(j for j in range(2, 12)
             if np.max(np.abs(sim.steady_state(state.net, f, {j: 0.0}) - f)) > 1.0)
    out = run_tool(state, "clamp_zero", {"node": f"g{j}"})
    assert out.cost == COST["clamp_zero"] and state.credits == BUDGET - 3
    assert isinstance(out.content["moved_vs_baseline"], dict)
    assert [h["kind"] for h in state.history] == ["measure", "clamp_zero"]
    assert state.history[1]["clamps"] == {j: 0.0} and state.history[1]["values"].shape == (12,)
    assert out.content["in_target_state_while_clamped"] is bool(
        sim.in_target(state.history[1]["values"]))
    json.dumps(out.content)


def test_time_series_is_compact(state):
    out = run_tool(state, "time_series", {"node": "g2", "mode": "zero", "duration": 10})
    assert out.cost == COST["time_series"]
    c = out.content
    assert set(c) >= {"onset", "change", "response_order", "final_values",
                      "in_target_state_while_clamped"}
    assert c["in_target_state_while_clamped"] is bool(sim.in_target(state.history[0]["values"]))
    assert c["onset"]["g2"] == 0.0 and set(c["change"]) == set(c["response_order"])
    order = [c["onset"][n] for n in c["response_order"]]
    assert order == sorted(order)
    assert len(json.dumps(c)) < 1500


def test_direct_target_moves_before_downstream_node(state):
    out = run_tool(state, "time_series", {"node": "g8", "mode": "zero"})  # seed 0: g8 -> g0 -> g3
    onset = out.content["onset"]
    assert onset["g0"] is not None and onset["g3"] is not None and onset["g0"] < onset["g3"]


def test_paid_result_says_discover_while_credits_remain(state):
    out = run_tool(state, "measure_steady_state", {"rationale": "baseline"})
    assert out.content["next"] == "discover"


def test_next_switches_to_confirm_at_seven_credits(state):
    state.credits = 7
    out = run_tool(state, "clamp_zero", {"node": "g5", "rationale": "g5 high; test g0"})
    assert out.content["next"].startswith("confirm:")
    assert "apply_intervention" in out.content["next"]


def test_apply_intervention_reports_states_and_success(state):
    win = next((j, m) for j in range(2, 12) for m, lvl in (("zero", 0.0), ("high", sim.X_MAX))
               if sim.intervene(state.net, {j: lvl})["success"])
    out = run_tool(state, "apply_intervention", {"clamps": [{"node": f"g{win[0]}", "mode": win[1]}]})
    c = out.content
    assert c["success"] is True and out.cost == COST["apply_intervention"]
    for key in ("before", "after", "released_after"):
        assert len(c[key]) == 12
    assert c["released_after"][1] > c["released_after"][0]
    assert state.phase == "intervention" and state.history[-1]["success"]
