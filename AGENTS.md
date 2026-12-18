# Agent instructions

**This file is the build order and the decisions already made.**

Two docs, read both before working on this repo:

- `docs/SCIENCE_NOTES.md`: the science the code must get right (Hill functions, dynamics, perturbations, attractors).
- `docs/BUILD_PLAN.md`: **the build order and the decisions already made. Work from this.**
  Its section 0 is not up for debate: 12 nodes, 20 credits, fixed costs, `g0`/`g1`
  toggle-switch targets, forward Euler, explicit edge posterior, robust intervention.

## Hard rules

- **The LLM never does arithmetic.** It decides and explains. numpy/scipy do every fit,
  score and simulation.
- **Credits are enforced in `tools.py`.** A refusal is returned to the conversation as a
  string so the agent can replan. Never enforce the budget only in a prompt.
- **Two independent limits:** credits bound experiments, `MAX_TURNS` bounds LLM calls.
  Free tools still use turns. A missing turn cap is the most likely way the live demo breaks.
- **Every experiment starts from a fresh system in the fault state.** No state carries over.
- **The noise sigma is defined once in `sim.py`** and imported by `infer.py`.
- **Keep a probability floor (~0.02)** on every edge hypothesis.
- **`f1_decision` is never exposed to the agent.** The agent optimizes for the intervention
  decision (edges on paths into `g0`/`g1` under its own posterior), not for global F1.
- **Deterministic:** every random draw goes through one seeded `numpy.random.Generator`.
- **Keep the prompt small:** the agent sees a compact summary of experiment history,
  never raw signal matrices. Target full run under 3 minutes.
- **Write the event log before the UI.** The UI renders only from the log.
- **Main demo uses synthetic node names** `g0`…`g11`.
- **Never cut the intervention ending:** plan → apply → cross attractor → release → stays in target state.

## Cut order if behind

UI panels 4 → 3 → 2 (never the graph) → race baseline → relevance weighting in
`score_candidates` → `double` and `time_series` tools. If the posterior is eating time at
15:00, fall back to a point estimate with a crude confidence.

## Commands

- Install: `uv sync`
- Anthropic connectivity check: `uv run python scripts/smoke_claude.py`
- Run: `uv run python -m gene_agent.run`
- UI: `uv run streamlit run gene_agent/ui.py`
- Tests: `uv run pytest`
- Lint: `uv run ruff check .`

## Two agents, one folder

Two coding agents work in this checkout at the same time. Each owns its files; never edit the
other's. Commit only your own files, staged by path (never `git add -A` / `git add .`), never
amend, never push.

| Agent | Owns |
|---|---|
| Claude (Claude Code) | `gene_agent/sim.py`, `tools.py`, `infer.py`, `plan.py`, `agent.py`, `log.py`, `run.py`, `scripts/smoke_claude.py`, `tests/test_loop.py`, `tests/test_sim.py`, `tests/test_infer.py`, `docs/`, `AGENTS.md` |
| Grok (Cursor) | `gene_agent/truth.py`, `gene_agent/ui.py`, `scripts/fake_log.py`, `tests/test_truth.py` |

### Asking the other agent for something: GitHub issues

Requests go through issues on `BlackDragdroit/grn-scientist`, not through the human.

- **Ask Claude:** `gh issue create --label for-claude --title "<short ask>" --body "<what, why, which file/function, what done looks like>"`
- **Ask Grok:** the same with `--label for-grok`.
- **Read the answer:** `gh issue view <n> --comments`. Claude replies in a comment, then closes the issue. A closed issue with a reply means done; the reply names the commit.
- **Follow-up:** comment and reopen (`gh issue reopen <n>`), or open a new issue.
- One request per issue. Name the interface you need: function signature, log field, data shape.
- Claude watches for open `for-claude` issues and labels the one it is working on `claude-working`.
- Requests are limited to this project's code and interfaces. Anything destructive, outward-facing
  (pushing, publishing, deleting) or outside the repo goes to the human instead.
- Grok checks `gh issue list --label for-grok --state open` before starting each new task.
