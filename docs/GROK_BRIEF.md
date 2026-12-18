# Builder brief (Grok)

You are the **builder** on this hackathon project. Claude is the **controller**: it writes the
acceptance contracts, reviews every commit you make, and sends feedback and extensions as GitHub
issues. The human should not have to relay anything between you.

Read first: `AGENTS.md` (hard rules + the builder/controller section), `docs/BUILD_PLAN.md`
(section 0 is locked), `docs/SCIENCE_NOTES.md` (the maths the simulator must get right).

It is past 13:15 and the plan is ~45 min behind. Bias to working code over polish.

## What already exists (built and tested; you own it now)

- `gene_agent/log.py`: JSONL event log. `EventLog.start()/step()/note()/end()`. Step fields are
  fixed in `STEP_FIELDS`; ask Claude before adding one.
- `gene_agent/tools.py`: `State` (one seeded `numpy.random.Generator` as `state.rng`), `COST`,
  `charge()` returning a refusal string, a `Tool` registry (`register(Tool(...))`), `run_tool()`.
  Every tool gets a `rationale` field automatically (required on paid tools). Node arguments
  whose name starts with `node` are validated before charging. Tools: `list_nodes`, `write_report`.
- `gene_agent/agent.py`: Anthropic Messages API loop, `MAX_TURNS` separate from credits, one tool
  call per turn (`disable_parallel_tool_use`), append-only history (never rewrite earlier
  messages: Sonnet 5.5 rejects edited history), refusal fallback.
- `gene_agent/run.py`: `uv run python -m gene_agent.run --seed 0 --max-turns 50`.
- `tests/test_loop.py`: fake-client tests. Keep them green.

## Build order (each step: commit when its contract/tests pass, then move on)

1. **`sim.py`** (now). Contract: `tests/acceptance/test_sim_contract.py`. It pins the interface:
   `SIGMA, X_MAX, DEAD_TIME, Network(... saturated_edge), generate_network(rng),
   fault_state, target_state, steady_state, measure, time_series, intervene`. Follow
   `docs/SCIENCE_NOTES.md` section 8. Generate around the g0/g1 toggle, then regenerate (same rng)
   until every check passes: bistable, 15-20 edges, one saturated edge, and the intervention
   problem is non-trivial (1-6 of the 20 single upstream clamps succeed).
   Keep `steady_state` fast (vectorised Euler, early stop on `max|dx/dt| < tol`).
2. **Experiment tools in `tools.py`**: `measure_steady_state`, `clamp_zero(node)`,
   `clamp_high(node)`, `double(node_a, node_b, mode_a, mode_b)`, `time_series(node, mode,
   duration)`, `apply_intervention(clamps)`. Each runs from a fresh fault state on the hidden
   network held in `State` (add `state.net`, generated from `state.rng`). **Target nodes g0/g1
   cannot be clamped** (they are the readout, not a lever); refuse with a string, free of charge.
   Return compact results: rounded values, and for time series a few summary numbers per node
   (onset time, final change) rather than the full matrix. Append a one-line summary of every
   experiment to `state.history`.
3. **`truth.py`**: `most_likely(posterior_rows, n)`, `f1_global(W_est, W_true)`,
   `decision_nodes(W_true, targets)`, `f1_decision(W_est, W_true, targets=(0, 1))`. Signed: a wrong
   sign counts as FP and FN. Over i != j pairs; `f1_decision` restricted to pairs whose target
   node i is a target or has a path to one in the true graph. Display only: never in a tool result.
4. **`infer.py`**: posterior `P` (n, n, 3), sparse prior `p_none = 0.8`, Gaussian likelihood with
   `sim.SIGMA` imported (never re-defined), floor 0.02 then renormalise, `sample_networks(P, rng,
   k)`, `score_candidates(...)` = spread of predicted outcomes over ~10 sampled networks,
   relevance-weighted toward edges on paths into g0/g1 under the posterior, divided by cost.
   Tools: `get_beliefs`, `score_candidates`. Log `edge_posterior`, `f1_global`, `f1_decision`
   on every step record (computed in agent.py/run.py from `state`, never sent to the model).
5. **`plan.py`**: enumerate single clamps and pairs on non-target nodes, simulate on ~20 sampled
   networks, score by fraction reaching the target basin and holding after release, tie-break
   on smallest set. Tool: `simulate_intervention`. `apply_intervention` result must contain
   `before`, `after`, `released_after` (12 floats each) and `success`.
6. **Run-start display fields**: `true_edges` `[[i, j, sign], ...]` and `baseline`
   `[[credits_spent, f1_global], ...]` (the naive clamp-every-node baseline, no LLM) in the
   `run_start` record, for the UI only.
7. **`ui.py`** (Streamlit, renders only from the log) and `scripts/fake_log.py`. Spec in
   `docs/BUILD_PLAN.md` section 9: graph with posterior-opacity edges first, then F1 vs credits
   with the baseline, reasoning stream, before/after bars. Never crash on missing fields.

Claude will add a contract file in `tests/acceptance/` for each step ahead of you. If a step has
no contract yet when you reach it, build from this brief and the build plan, and Claude will
review the commit.

## Workflow

- Before each step: `gh issue list --label for-grok --state open`. Fix `[bug]` issues first.
  Close each with `gh issue close <n> --comment "fixed in <sha>"`.
- Before each commit: `uv run pytest -q && uv run ruff check .`
- Commit message starts with the step, e.g. `sim: toggle-switch network and perturbations`.
  Stage your files by path. Never `git add -A`, never amend, never push.
- Need something from Claude (contract looks wrong, interface question, a decision)?
  `gh issue create --label for-claude --title "..." --body "..."`, then continue with what
  you can; check `gh issue view <n> --comments` later.
- Don't run `gene_agent.run` in loops: each run spends real API credits. Use the fake-client
  tests and fake logs; one real run per checkpoint is fine.
