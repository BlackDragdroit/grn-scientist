"""Tool implementations and credit accounting. The budget is enforced here, never only in a prompt.

Each tool is registered with its Anthropic schema (`input_schema`, not `parameters`) and the
COST key it is charged under. A refusal (not enough credits, unknown node, bad args) goes back
to the conversation as a plain string so the agent can replan.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

COST = {"measure": 1, "clamp_zero": 2, "clamp_high": 2,
        "double": 3, "time_series": 4, "apply_intervention": 3}

N_NODES = 12
TARGETS = ("g0", "g1")
BUDGET = 20


@dataclass
class State:
    seed: int = 0
    credits: int = BUDGET
    n_nodes: int = N_NODES
    targets: tuple[str, ...] = TARGETS
    phase: str = "discovery"
    done: bool = False
    report: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)  # compact experiment summaries
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        # The one seeded generator every random draw goes through.
        self.rng = np.random.default_rng(self.seed)

    @property
    def nodes(self) -> list[str]:
        return [f"g{i}" for i in range(self.n_nodes)]


def charge(state: State, action: str) -> str | None:
    """Deduct credits for `action`. Returns a refusal string if unaffordable, else None."""
    cost = COST[action]
    if cost > state.credits:
        return (f"Not enough credits for {action} (costs {cost}). "
                f"Remaining: {state.credits}")
    state.credits -= cost
    return None


@dataclass
class Tool:
    name: str
    description: str
    properties: dict[str, Any]
    fn: Callable[..., Any]
    cost_key: str | None = None  # None = free
    required: tuple[str, ...] = ()

    @property
    def cost(self) -> int:
        return COST[self.cost_key] if self.cost_key else 0

    def schema(self) -> dict[str, Any]:
        # Every tool takes a rationale: the reasoning panel must not depend on the model
        # choosing to emit text. Required on experiments that cost credits.
        required = list(self.required) + (["rationale"] if self.cost_key else [])
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {**self.properties, "rationale": RATIONALE_SCHEMA},
                "required": required,
                "additionalProperties": False,
            },
        }


RATIONALE_SCHEMA = {
    "type": "string",
    "description": "One or two sentences: why this is the most useful next step.",
}


TOOLS: dict[str, Tool] = {}


def register(tool: Tool) -> Tool:
    TOOLS[tool.name] = tool
    return tool


def tool_schemas() -> list[dict[str, Any]]:
    return [t.schema() for t in TOOLS.values()]


@dataclass
class ToolOutcome:
    """What one tool call produced: the value sent back to the model, and what was charged."""
    content: Any          # dict on success, str on refusal/error
    cost: int = 0
    is_error: bool = False


def run_tool(state: State, name: str, args: dict[str, Any]) -> ToolOutcome:
    tool = TOOLS.get(name)
    args = {k: v for k, v in args.items() if k != "rationale"}  # logged by the caller
    if tool is None:
        return ToolOutcome(f"Unknown tool {name!r}. Available: {sorted(TOOLS)}", is_error=True)

    missing = [k for k in tool.required if k not in args]
    if missing:
        return ToolOutcome(f"{name} is missing arguments: {missing}", is_error=True)

    bad = _check_nodes(state, args)
    if bad:
        return ToolOutcome(bad, is_error=True)

    if tool.cost_key:
        refusal = charge(state, tool.cost_key)
        if refusal:
            return ToolOutcome(refusal, is_error=True)

    result = tool.fn(state, **args)
    return ToolOutcome(result, cost=tool.cost)


def _check_nodes(state: State, args: dict[str, Any]) -> str | None:
    """Validate node-name arguments before charging, so a typo never costs credits."""
    for key, value in args.items():
        if key.startswith("node") and value not in state.nodes:
            return f"Unknown node {value!r} for {key}. Nodes are {state.nodes[0]}..{state.nodes[-1]}."
    return None


# --- tools -------------------------------------------------------------------------------

def _list_nodes(state: State) -> dict[str, Any]:
    return {
        "nodes": state.nodes,
        "count": state.n_nodes,
        "target_nodes": list(state.targets),
        "costs": COST,
        "credits_left": state.credits,
    }


def _write_report(state: State, summary: str) -> dict[str, Any]:
    state.report = summary
    state.done = True
    return {"ok": True, "credits_left": state.credits}


register(Tool(
    name="list_nodes",
    description=("List the node names, how many there are, which are the target nodes that "
                 "define the system state, and the credit cost of every experiment. Free."),
    properties={},
    fn=_list_nodes,
))

register(Tool(
    name="write_report",
    description=("Finish the run with a short final summary: what you learned about the network, "
                 "the intervention you chose and whether it worked. Ends the run. Free."),
    properties={"summary": {"type": "string", "description": "Final summary, a few sentences."}},
    required=("summary",),
    fn=_write_report,
))
