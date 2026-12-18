# Agent instructions

Two docs, read both before working on this repo:

- `docs/BRIEFING.md`: the *why* and the science (Hill functions, dynamics, prior art, judge Q&A).
- `docs/BUILD_PLAN.md`: **the build order and the decisions already made. Work from this.**
  Its section 0 is not up for debate: 12 genes, 20 credits, fixed costs, `g0`/`g1`
  toggle-switch targets, forward Euler, explicit edge posterior, robust intervention.

## Hard rules

- **The LLM never does arithmetic.** It decides and explains. numpy/scipy do every fit,
  score and simulation.
- **Credits are enforced in `tools.py`.** A refusal is returned to the conversation as a
  string so the agent can replan. Never enforce the budget only in a prompt.
- **Two independent limits:** credits bound experiments, `MAX_TURNS` bounds LLM calls.
  Free tools still use turns. A missing turn cap is the most likely way the live demo breaks.
- **Every experiment starts from a fresh cell in the disease state.** No state carries over.
- **The noise sigma is defined once in `sim.py`** and imported by `infer.py`.
- **Keep a probability floor (~0.02)** on every edge hypothesis.
- **`f1_decision` is never exposed to the agent.** The agent optimizes for the intervention
  decision (edges on paths into `g0`/`g1` under its own posterior), not for global F1.
- **Deterministic:** every random draw goes through one seeded `numpy.random.Generator`.
- **Keep the prompt small:** the agent sees a compact summary of experiment history,
  never raw expression matrices. Target full run under 3 minutes.
- **Write the event log before the UI.** The UI renders only from the log.
- **Main demo uses synthetic gene names** `g0`…`g11`.
- **Never cut the intervention ending:** plan → apply → cross attractor → release → stays healthy.

## Cut order if behind

UI panels 4 → 3 → 2 (never the graph) → race baseline → relevance weighting in
`score_candidates` → `double` and `time_series` tools. If the posterior is eating time at
15:00, fall back to a point estimate with a crude confidence.

## Commands

- Install: `uv sync`
- Grok connectivity check: `uv run python scripts/smoke_grok.py`
- Run: `uv run python -m gene_agent.run`
- UI: `uv run streamlit run gene_agent/ui.py`
- Tests: `uv run pytest`
- Lint: `uv run ruff check .`
