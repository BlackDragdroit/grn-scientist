# Agent instructions

Read `docs/BRIEFING.md` before working on this repo. It is the plan.

## Hard rules

- **The LLM never does arithmetic.** It decides and explains. numpy/scipy do every fit,
  score and simulation.
- **Budget is enforced in `tools.py`**, never only in a prompt.
- **Deterministic:** every random draw goes through a seeded `numpy.random.Generator`.
- **Keep the prompt small:** the agent sees a compact summary of experiment history,
  never raw expression matrices.
- **Main demo uses synthetic gene names** (memorization test).
- **Never cut the intervention ending** (apply → cross attractor → release → stays).

## Cut order if behind

UI polish → baseline race → time-series tool.

## Commands

- Install: `uv sync`
- Grok smoke test: `uv run python scripts/smoke_grok.py`
- UI: `uv run streamlit run src/grn_scientist/app.py`
- Tests: `uv run pytest`
- Lint: `uv run ruff check .`
