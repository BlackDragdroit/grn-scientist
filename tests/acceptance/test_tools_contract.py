"""Acceptance contract for the experiment tools in gene_agent/tools.py (controller-owned).

Skipped until tools.py registers clamp_zero. Run: uv run pytest tests/acceptance -q

Tool surface (names and arguments the agent sees):
    measure_steady_state()                                cost 1
    clamp_zero(node) / clamp_high(node)                   cost 2
    double(node_a, mode_a, node_b, mode_b)                cost 3   mode in {"zero", "high"}
    time_series(node, mode, duration?)                    cost 4
    apply_intervention(clamps=[{"node", "mode"}, ...])    cost 3   1-2 clamps
Target nodes g0/g1 are readout only: clamping them is refused, free of charge.
Every paid tool appends one entry to state.history. Results stay compact (no raw matrices).
"""

import json

import numpy as np
import pytest

from gene_agent import tools
from gene_agent.tools import COST, State, run_tool

if "clamp_zero" not in tools.TOOLS:
    pytest.skip("experiment tools not implemented yet", allow_module_level=True)

R = "test rationale"
CALLS = [
    ("measure_steady_state", {}, "measure"),
    ("clamp_zero", {"node": "g5"}, "clamp_zero"),
    ("clamp_high", {"node": "g5"}, "clamp_high"),
    ("double", {"node_a": "g4", "mode_a": "zero", "node_b": "g7", "mode_b": "high"}, "double"),
    ("time_series", {"node": "g5", "mode": "zero"}, "time_series"),
    ("apply_intervention", {"clamps": [{"node": "g5", "mode": "zero"}]}, "apply_intervention"),
]
TARGET_CALLS = [
    ("clamp_zero", {"node": "g0"}),
    ("clamp_high", {"node": "g1"}),
    ("double", {"node_a": "g1", "mode_a": "high", "node_b": "g7", "mode_b": "zero"}),
    ("time_series", {"node": "g0", "mode": "zero"}),
    ("apply_intervention", {"clamps": [{"node": "g0", "mode": "zero"}]}),
]


def _run(state, name, args):
    return run_tool(state, name, {**args, "rationale": R})


def test_seed_alone_fixes_the_hidden_network():
    a = State(seed=3)
    b = State(seed=3)
    b.rng.random(5)                      # e.g. a free tool sampling first
    run_tool(b, "list_nodes", {})
    assert np.array_equal(a.net.W, b.net.W)
    assert np.allclose(a.net.beta, b.net.beta)


@pytest.mark.parametrize("name,args,cost_key", CALLS)
def test_cost_history_and_compact_result(name, args, cost_key):
    s = State(seed=0)
    out = _run(s, name, args)
    assert not out.is_error, out.content
    assert out.cost == COST[cost_key] and s.credits == tools.BUDGET - COST[cost_key]
    assert len(s.history) == 1, "one history entry per paid experiment"
    text = json.dumps(out.content)
    assert len(text) < 1500, f"{name} result is {len(text)} chars; keep the prompt small"
    if name != "apply_intervention":
        assert all(f'"g{i}"' in text for i in range(12)), "report every node by name"


@pytest.mark.parametrize("name,args", TARGET_CALLS)
def test_target_nodes_cannot_be_clamped(name, args):
    s = State(seed=0)
    out = _run(s, name, args)
    assert out.is_error and isinstance(out.content, str)
    assert s.credits == tools.BUDGET and not s.history


def test_bad_mode_is_refused_free():
    s = State(seed=0)
    out = _run(s, "time_series", {"node": "g5", "mode": "sideways"})
    assert out.is_error and s.credits == tools.BUDGET


def test_refusal_when_out_of_credits():
    s = State(seed=0, credits=3)
    out = _run(s, "time_series", {"node": "g5", "mode": "zero"})
    assert out.is_error and "Remaining: 3" in out.content and s.credits == 3


def test_time_series_reports_onsets():
    s = State(seed=0)
    out = _run(s, "time_series", {"node": "g5", "mode": "zero"})
    onset = out.content["onset"]
    assert set(onset) == {f"g{i}" for i in range(12)}
    assert all(v is None or v >= 0 for v in onset.values())


def test_apply_intervention_reports_and_switches_phase():
    s = State(seed=0)
    out = _run(s, "apply_intervention", {"clamps": [{"node": "g5", "mode": "high"}]})
    r = out.content
    for key in ("before", "after", "released_after"):
        assert len(r[key]) == 12
    assert isinstance(r["success"], bool)
    assert s.phase == "intervention"


def test_apply_intervention_takes_at_most_two_clamps():
    s = State(seed=0)
    clamps = [{"node": f"g{i}", "mode": "zero"} for i in (3, 4, 5)]
    out = _run(s, "apply_intervention", {"clamps": clamps})
    assert out.is_error and s.credits == tools.BUDGET
