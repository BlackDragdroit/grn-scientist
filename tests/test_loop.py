"""Agent loop, credit accounting and event log, with a scripted fake client (no API calls)."""

from types import SimpleNamespace

import pytest

from gene_agent import tools
from gene_agent.agent import run_agent
from gene_agent.log import EventLog, read_log
from gene_agent.tools import COST, State, Tool, charge, register, run_tool, tool_schemas


def _tool_use(name, inp, i):
    return SimpleNamespace(type="tool_use", name=name, input=inp, id=f"tu_{i}")


def _resp(*blocks, stop="tool_use"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop, stop_details=None)


class FakeClient:
    """Plays back a fixed list of responses; records what each request carried."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})  # snapshot
        return self.responses.pop(0)


@pytest.fixture
def paid_tool():
    """A throwaway charged tool, removed again after the test."""
    t = register(Tool(name="probe", description="test", properties={"node": {"type": "string"}},
                      required=("node",), cost_key="clamp_zero",
                      fn=lambda state, node: {"node": node}))
    yield t
    tools.TOOLS.pop("probe")


def test_charge_refuses_without_spending():
    s = State(credits=1)
    assert charge(s, "clamp_zero").startswith("Not enough credits")
    assert s.credits == 1
    assert charge(s, "measure") is None and s.credits == 0


def test_run_tool_refusal_is_a_string(paid_tool):
    s = State(credits=COST["clamp_zero"])
    assert run_tool(s, "probe", {"node": "g3"}).cost == 2
    out = run_tool(s, "probe", {"node": "g3"})
    assert out.is_error and isinstance(out.content, str) and "Remaining: 0" in out.content


def test_unknown_node_costs_nothing(paid_tool):
    s = State()
    out = run_tool(s, "probe", {"node": "g99"})
    assert out.is_error and s.credits == tools.BUDGET


def test_schemas_use_input_schema_and_require_rationale(paid_tool):
    by_name = {t["name"]: t for t in tool_schemas()}
    assert all("input_schema" in t and "parameters" not in t for t in by_name.values())
    assert "rationale" in by_name["probe"]["input_schema"]["required"]
    assert "rationale" in by_name["list_nodes"]["input_schema"]["required"]  # free tools too (#14)


def test_loop_logs_every_call_and_finishes(tmp_path, paid_tool):
    client = FakeClient([
        _resp(_tool_use("list_nodes", {}, 1)),
        _resp(_tool_use("probe", {"node": "g2", "rationale": "g2 might feed g0"}, 2)),
        _resp(_tool_use("write_report", {"summary": "done"}, 3)),
    ])
    log = EventLog(tmp_path / "run.jsonl")
    s = State()
    summary = run_agent(s, log, model="test-model", max_turns=10, client=client, echo=False)

    assert summary["stop"] == "done" and summary["turns"] == 3
    steps = [r for r in read_log(log.path) if r["kind"] == "step"]
    assert [r["action"] for r in steps] == ["list_nodes", "probe", "write_report"]
    assert steps[1]["reasoning"] == "g2 might feed g0"
    assert "rationale" not in steps[1]["args"] and steps[1]["credits_left"] == 18
    # History is append-only: user, then assistant/user pairs.
    roles = [m["role"] for m in client.requests[-1]["messages"]]
    assert roles == ["user", "assistant", "user", "assistant", "user"]
    assert client.requests[0]["tool_choice"]["disable_parallel_tool_use"] is True


def test_turn_cap_stops_a_free_tool_loop(tmp_path):
    client = FakeClient([_resp(_tool_use("list_nodes", {}, i)) for i in range(10)])
    log = EventLog(tmp_path / "run.jsonl")
    summary = run_agent(State(), log, model="test-model", max_turns=3, client=client, echo=False)
    assert summary["stop"] == "turn_cap" and summary["turns"] == 3


def test_refusal_stops_the_run(tmp_path):
    client = FakeClient([_resp(stop="refusal")])
    log = EventLog(tmp_path / "run.jsonl")
    assert run_agent(State(), log, model="test-model", client=client, echo=False)["stop"] == "refusal"


def test_log_rejects_unknown_fields(tmp_path):
    with pytest.raises(ValueError):
        EventLog(tmp_path / "x.jsonl").step(step=1, bogus=2)


def test_pace_sleeps_after_each_step_and_is_excluded_from_seconds(tmp_path, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr("gene_agent.agent.time.sleep", lambda s: slept.append(s))
    client = FakeClient([
        _resp(_tool_use("list_nodes", {}, 1)),
        _resp(_tool_use("write_report", {"summary": "done"}, 2)),
    ])
    log = EventLog(tmp_path / "paced.jsonl")
    summary = run_agent(State(), log, model="test-model", client=client, echo=False, pace=1.5)
    assert slept == [1.5, 1.5]
    assert summary["pace_seconds"] >= 0
    end = next(r for r in read_log(log.path) if r["kind"] == "run_end")
    assert end["seconds"] == summary["seconds"]
    assert "pace_seconds" in end
