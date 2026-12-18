"""The LLM loop on the Anthropic Messages API.

Two independent limits: credits bound experiments (enforced in tools.py), MAX_TURNS bounds
LLM calls. Free tools still use turns, so the turn cap is what stops a free-tool loop.

Decisions:
- One tool call per turn (`disable_parallel_tool_use`), so the credit count and the log
  never desync from what the agent saw.
- The history is append-only: assistant content goes back unchanged (thinking blocks
  included, which Sonnet 5.5 requires). Each tool result is kept compact instead.
- The LLM does no arithmetic; it decides and explains.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import anthropic
import numpy as np

from gene_agent.infer import posterior
from gene_agent.log import EventLog
from gene_agent.tools import COST, State, run_tool, tool_schemas
from gene_agent.truth import f1_decision, f1_global, most_likely

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TURNS = 50
# Models that accept the server-side refusal fallback ("default" routes by refusal category).
FALLBACK_MODELS = {"claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2", "claude-fable-5-1"}

SYSTEM_PROMPT = """\
You are an autonomous scientist. A hidden dynamical system of interacting nodes is stuck in a \
fault state. Your job: work out enough of its signed, directed regulatory structure to plan the \
smallest intervention that moves it into the target state, apply it, and confirm it holds.

How you work:
- Every experiment costs credits from a fixed budget, and the budget is too small to probe every \
node. Spend credits where the remaining uncertainty would change which intervention you choose, \
not to map the whole network. Edges on paths into the target nodes matter; edges elsewhere \
do not.
- Each experiment starts from a fresh system in the fault state. Nothing carries over.
- Target nodes g0 and g1 are the readout. They cannot be clamped, in experiments or interventions.
- Never do arithmetic or statistics yourself. The tools compute beliefs, scores and simulations; \
you decide what to do next and explain why.
- Call one tool per turn, and fill in its rationale field on every tool, including free ones \
(list_nodes, get_beliefs, score_candidates, plan_intervention, simulate_intervention, \
write_report). Each rationale names a hypothesis and the result that would confirm or refute \
it. Example: "g11 may act on g0; if clamp_zero(g11) drops g0, that edge matters." Never write \
empty labels such as "probe", "top score", or "test for effect".
- Match clamp direction to the measured baseline: clamp_zero a node that is currently high, \
clamp_high a node that is currently low. Clamping a node that is already at that level barely \
moves it and wastes credits.
- You also have a limited number of turns, shown in every tool result. Free tools still use turns.
- Paid experiment results include a next field. Follow it unless you have a specific reason not to, \
and say that reason in the rationale.

Phases:
1. Discover. Start with measure_steady_state (repeat once so the baseline is stable). Then use \
score_candidates and get_beliefs, and run unused high-ranked candidates from score_candidates, \
in the direction that moves the node off its baseline. Prefer clamps on nodes that can affect \
g0/g1. Do not use double during discovery: it costs 3 credits. A double is only for testing a \
2-clamp candidate that plan_intervention returned. A time series is worth its cost when a clamp \
moved several nodes and you need to tell a direct effect from an indirect one. If a discovery \
clamp already flipped g0/g1 into the target state, that clamp set is a candidate intervention. \
Stop discovery while at least 7 credits remain.
2. Plan. Call plan_intervention. Then confirm: run the top single-clamp candidates as real clamp \
experiments, 2 credits each, until one result has in_target_state_while_clamped true (g0 low, \
g1 high). A clamp that showed the target state while held is the intervention to apply. Check \
that clamp set with simulate_intervention and cite its success_fraction. If none of the \
candidates flips and the remaining credits only cover apply_intervention, apply the best \
simulated set and say that no flip was observed.
3. Apply. Apply only a clamp set that was observed to flip, unless no candidate flipped and \
credits only allow the apply. Before apply_intervention you must call simulate_intervention on \
the exact chosen clamps. In the apply_intervention rationale, cite that call's success_fraction \
and the observed flip when there was one. Call apply_intervention with 1-2 clamps on non-target \
nodes. Read before, after, and released_after. Success means the system reached the target \
state and stayed there after the clamps were released.
4. Report. Call write_report with what you learned, the intervention, whether it held, and \
credits_used (credits spent this run; include the number in the summary). If apply_intervention \
failed and credits remain, you may plan once more; otherwise report.
"""


def goal_message(state: State) -> str:
    return (
        f"The system has {state.n_nodes} nodes ({state.nodes[0]}..{state.nodes[-1]}). "
        f"The target nodes are {', '.join(state.targets)}: in the fault state "
        f"{state.targets[0]} is high and {state.targets[1]} low; the target state is the reverse. "
        f"You have {state.credits} credits. Costs: {json.dumps(COST)}. "
        f"Every rationale names a hypothesis and the result that would confirm or refute it. "
        f"Clamp a node away from its baseline (high nodes to zero, low nodes to high). "
        f"Before apply_intervention, call simulate_intervention on the chosen clamps and cite "
        f"success_fraction. The write_report summary must include credits_used. Begin."
    )


def run_agent(
    state: State,
    log: EventLog,
    model: str | None = None,
    max_turns: int | None = None,
    effort: str | None = None,
    client: anthropic.Anthropic | None = None,
    echo: bool = True,
    pace: float = 0.0,
) -> dict[str, Any]:
    model = model or os.getenv("AGENT_MODEL", DEFAULT_MODEL)
    max_turns = max_turns or int(os.getenv("MAX_TURNS", str(MAX_TURNS)))
    effort = effort or os.getenv("AGENT_EFFORT", "medium")
    client = client or anthropic.Anthropic()

    extra: dict[str, Any] = {}
    if model in FALLBACK_MODELS:
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    messages: list[dict[str, Any]] = [{"role": "user", "content": goal_message(state)}]
    turns, step, stop = 0, 0, "unknown"
    t0 = time.time()
    pace_s = 0.0
    pace = max(0.0, float(pace or 0.0))

    while not state.done:
        if turns >= max_turns:
            stop = "turn_cap"
            log.note(event="turn_cap", turn=turns)
            break

        resp = client.beta.messages.create(
            model=model,
            max_tokens=8000,
            system=SYSTEM_PROMPT,
            tools=tool_schemas(),
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": effort},
            messages=messages,
            **extra,
        )
        turns += 1
        messages.append({"role": "assistant", "content": resp.content})
        reasoning = _reasoning(resp.content)

        if resp.stop_reason == "refusal":
            stop = "refusal"
            log.note(event="refusal", turn=turns, detail=str(resp.stop_details))
            break

        results = []
        for block in resp.content:
            if block.type != "tool_use":
                continue
            args = dict(block.input)
            why = str(args.pop("rationale", "") or "").strip() or reasoning
            out = run_tool(state, block.name, args)
            step += 1
            P = posterior(state.history, state.n_nodes)
            W_est = most_likely(P, state.n_nodes)
            log.step(
                step=step, turn=turns, action=block.name, args=args,
                cost=out.cost, credits_left=state.credits, reasoning=why,
                phase=state.phase, result=out.content,
                edge_posterior=np.round(P, 3).tolist(),
                f1_global=round(f1_global(W_est, state.net.W), 3),
                f1_decision=round(f1_decision(W_est, state.net.W), 3),
            )
            if echo:
                _echo(step, block.name, args, out.cost, state.credits, why)
            if pace > 0:
                slept = time.time()
                time.sleep(pace)
                pace_s += time.time() - slept
            content = out.content if isinstance(out.content, str) else {
                **out.content, "credits_left": state.credits, "turns_left": max_turns - turns}
            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": content if isinstance(content, str) else json.dumps(content),
                **({"is_error": True} if out.is_error else {}),
            })

        if not results:  # model stopped calling tools
            stop = "no_tool_call" if resp.stop_reason != "max_tokens" else "max_tokens"
            log.note(event=stop, turn=turns, text=reasoning)
            break
        messages.append({"role": "user", "content": results})
    else:
        stop = "done"

    # seconds is model+tool time only. Projector pacing is reported separately so a
    # --pace run is still comparable with the unpaced timings.
    summary = {"stop": stop, "turns": turns, "steps": step, "credits_left": state.credits,
               "seconds": round(time.time() - t0 - pace_s, 1), "model": model,
               "report": state.report}
    if pace > 0:
        summary["pace_seconds"] = round(pace_s, 1)
    log.end(**summary)
    return summary


def _reasoning(content: list[Any]) -> str:
    """The model's stated rationale: visible text first, else the thinking summary."""
    text = "".join(b.text for b in content if b.type == "text").strip()
    if text:
        return text
    return "\n".join(getattr(b, "thinking", "") or "" for b in content
                     if b.type == "thinking").strip()


def _echo(step: int, name: str, args: Any, cost: int, credits: int, reasoning: str) -> None:
    why = " ".join(reasoning.split())[:160]
    print(f"[{step:>2}] {name}({json.dumps(args)[:80]})  -{cost}  credits={credits}  | {why}")
