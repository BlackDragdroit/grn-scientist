# Build plan — autonomous scientist for directed state networks

Companion to `SCIENCE_NOTES.md`. That file has the science the implementation must get
right (Hill functions, dynamics, what clamp_zero/clamp_high actually do, attractors).
**This file is the build order and the decisions already made.** Read the science notes
first for context, then work from this.

Six hours, solo, 12:00–18:00. Demo at 20:00.

---

## 0. Decisions already made — do not relitigate

| Decision | Value |
|---|---|
| Nodes in network | 12 |
| Experiment budget | 20 credits |
| Credits reserved for intervention | ~3 |
| Max LLM turns (separate limit) | 50–60 |
| Target full-run wall time | under 3 minutes |
| Node naming in main demo | synthetic / shuffled (`g0`…`g11`) |
| Random seed | fixed and judge-settable |
| LLM provider | **Anthropic API** (own key, `ANTHROPIC_API_KEY`) — not xAI |
| Default model | `claude-sonnet-5-5` |
| Model override | env var / CLI flag, **not** a UI dropdown |
| Integrator | forward Euler, small dt — fine at this size |
| Edge beliefs | explicit posterior over {activator, repressor, none} per ordered pair |
| Intervention choice | robust across sampled networks, not optimal on the point estimate |
| Target nodes `g0`/`g1` | readout only: never clamped, in experiments or interventions (refused free of charge) |
| UI | built last, renders a structured event log |

**Credit costs:**

```python
COST = {"measure": 1, "clamp_zero": 2, "clamp_high": 2,
        "double": 3, "time_series": 4, "apply_intervention": 3}
```

Why 12 nodes and 20 credits: the naive baseline (disable every node) needs
12 × 2 = 24 credits and only has 20. **It literally cannot afford to look at every
node once.** That's the demo line.

---

## 1. File layout

```
gene_agent/
  sim.py      network generation, ODE integration, perturbations
  truth.py    ground-truth scoring (global F1 + decision-relevant F1)
  infer.py    posterior over network structure from accumulated data
  plan.py     intervention planning under uncertainty
  tools.py    tool implementations + credit accounting
  agent.py    the LLM loop
  log.py      structured event log
  ui.py       renderer over the log
  run.py      entrypoint
```

---

## 2. Core data structures

**Network (ground truth and any sampled network use the same shape):**

```python
@dataclass
class Network:
    n_nodes: int
    W: np.ndarray        # (n,n) signed strengths; W[i][j] = effect of j on i
                         # +1 activator, -1 repressor, 0 no edge
    beta: np.ndarray     # max production rate per node
    gamma: np.ndarray    # removal rate per node
    K: float = 0.5       # Hill threshold
    n_hill: float = 2.0  # cooperativity
```

**Belief state (what `infer.py` maintains):**

```python
# P[i, j] = [p_activator, p_repressor, p_none]  for "j regulates i"
P: np.ndarray  # shape (n, n, 3), rows sum to 1
```

**Event log record — append one per agent turn, from the very first line of code:**

```python
{
  "step": 7,
  "action": "time_series",
  "args": {"node": "g1", "duration": 40},
  "cost": 4,
  "credits_left": 11,
  "reasoning": "g4 and g7 both moved when g1 was clamped to zero ...",
  "edge_posterior": [[i, j, p_act, p_rep, p_none], ...],
  "f1_global": 0.62,
  "f1_decision": 0.91,
  "phase": "discovery"
}
```

Everything the UI needs comes from this list. **Write the log before writing the
UI.** It is also the backup video (replay it) and the fallback if the UI is cut.

---

## 3. `sim.py` — the world

### Dynamics

For each node i:

```
dx_i/dt = beta_i * f_i(x) - gamma_i * x_i
```

`f_i(x)` combines regulators of node i:
- activator j: `x_j**n / (K**n + x_j**n)`
- repressor j: `K**n / (K**n + x_j**n)`
- combine multiplicatively (AND-like). If node i has no regulators, f_i = 1.

Forward Euler, dt ~0.01, integrate until `max|dx/dt| < tol` or a step cap.

### Network generation — bistability is not optional

**Build the network around a toggle switch.** Nodes `g0` and `g1` mutually repress
with n_hill = 2. That reliably produces two stable attractors, which become your
fault and target states. Do not rely on a random network happening to be
bistable — it usually won't be.

Then attach the remaining 10 nodes: a mix of edges into and out of the switch plus
some peripheral structure. Keep total edges around 15–20 so the problem is solvable
in budget.

Define:
- `FAULT` = the attractor with g0 high, g1 low
- `TARGET` = the attractor with g1 high, g0 low

**`g0` and `g1` are the target nodes** — the readout that defines the system state.
This is given to the agent as part of the goal. It does not have to discover which
nodes define the target state; it has to discover what controls them.

Verify both attractors are reachable and stable at generation time; regenerate if
not.

### Realism — this is what makes a naive agent fail

- Gaussian measurement noise on all readouts, sigma ~5% of the dynamic range.
  **Export this sigma** — `infer.py` needs the same value for its likelihood.
- A dead time before a perturbation takes effect (a few integration steps)
- At least one edge deep in saturation, so it looks absent from the baseline state
- Optional: one hidden quirk (a non-monotonic edge, or one noisy sensor)

### Perturbation semantics — important

**Every experiment starts from a fresh system at the baseline (fault) state.**
State does not carry over between experiments. Reset before each one.

- `clamp_zero(i)`: `beta_i = 0`, `x_i = 0`, hold
- `clamp_high(i)`: clamp `x_i = x_max`, bypass its own production
- `double(i, j)`: both applied simultaneously — this is ONE experiment, not two

---

## 4. `tools.py` — the agent's surface

| Tool | Cost | Returns |
|---|---|---|
| `list_nodes()` | 0 | names, count, which are the target nodes |
| `measure_steady_state()` | 1 | signal vector |
| `clamp_zero(node)` | 2 | signal vector after perturbation |
| `clamp_high(node)` | 2 | same |
| `double(node_a, node_b)` | 3 | same |
| `time_series(perturbation, duration)` | 4 | signals over time — gives causal ordering |
| `get_beliefs()` | 0 | current edge posterior + most likely network |
| `score_candidates(candidates)` | 0 | expected information gain per candidate experiment |
| `simulate_intervention(set)` | 0 | predicted outcome on SAMPLED networks |
| `apply_intervention(set)` | 3 | real outcome on the HIDDEN network |
| `write_report()` | 0 | final summary |

**The split that matters:** `simulate_intervention` runs on the agent's own beliefs
(free — it is just reasoning), `apply_intervention` runs on ground truth
(expensive — it is a real experiment).

**Credit refusal must go back into the conversation:**

```python
def charge(action):
    if COST[action] > state.credits:
        return f"Not enough credits. Remaining: {state.credits}"
    state.credits -= COST[action]
```

The agent then replans around what it can still afford — good behaviour to show
late in the run.

---

## 5. `agent.py` — the loop

**Anthropic Messages API.** Note the differences from OpenAI-style tool calling —
these are the things that cost time if you get them wrong:

- tool schemas use **`input_schema`**, not `parameters`
- the system prompt is a **top-level `system=` argument**, not a message
- responses are a **list of content blocks**; a single response can contain both a
  `text` block (your reasoning log, free) and one or more `tool_use` blocks
- tool results go back as a **user message containing `tool_result` blocks**, each
  referencing the originating `tool_use_id`

```python
import anthropic, json, os

client = anthropic.Anthropic()                     # reads ANTHROPIC_API_KEY
MODEL = os.getenv("AGENT_MODEL", "claude-sonnet-5-5")

messages, turns = [{"role": "user", "content": GOAL}], 0

while state.credits > 0 and turns < MAX_TURNS and not state.done:
    resp = client.messages.create(
        model=MODEL, max_tokens=2000,
        system=SYSTEM_PROMPT, tools=TOOL_SCHEMAS, messages=messages,
    )
    messages.append({"role": "assistant", "content": resp.content})

    reasoning = "".join(b.text for b in resp.content if b.type == "text")
    results = []
    for b in resp.content:
        if b.type == "tool_use":
            out = run_tool(b.name, b.input)        # charges credits in here
            log.append(build_record(b, out, reasoning))
            results.append({"type": "tool_result",
                            "tool_use_id": b.id,
                            "content": json.dumps(out)})

    if not results:                                 # model stopped calling tools
        break
    messages.append({"role": "user", "content": results})
    turns += 1
```

Tool schema shape:

```python
{"name": "clamp_zero",
 "description": "Clamp a node to zero and hold it, then measure steady state. Costs 2 credits.",
 "input_schema": {"type": "object",
                  "properties": {"node": {"type": "string"}},
                  "required": ["node"]}}
```

**Parallel tool use.** Claude can emit several `tool_use` blocks in one response, so
a single turn may spend more than one experiment's worth of credits. Two options —
pick one and be deliberate:
- charge each block (realistic — experiments can run in parallel), or
- instruct in the system prompt to call one experiment tool at a time, and ignore
  extra blocks beyond the first budgeted one.

Either is fine; silently assuming one-tool-per-turn is not, because the credit
display will desync from reality mid-demo.

**Reasoning comes free.** The `text` block in the same response is the model's
stated rationale — log it directly, no extra call needed.

**Two independent limits.** Credits bound experiments; `MAX_TURNS` bounds LLM calls.
Free tools consume turns but no credits — without the turn cap, an agent that keeps
re-fitting and re-scoring loops forever and the demo stalls on stage. **This is the
most likely way the live demo breaks.**

**The LLM does no arithmetic.** It decides and interprets; numpy/scipy compute.

**Context management:** summarize experiment history into a compact state each turn.
Do not append raw signal matrices to the prompt every turn — context grows,
latency grows, the run blows past 3 minutes.

### What the agent optimizes — read this carefully

**Not global F1.** The agent needs the part of the network that controls the
fault/target switch. Edges far from that decision are irrelevant no matter how
confident it is about them.

It cannot compute a decision-restricted F1 for itself — which edges matter depends
on the true network, and scoring itself on that would leak the answer. What it
*does* have is the target nodes (`g0`, `g1`, given in the goal). So
"decision-relevant" is computable from its own beliefs as **edges on paths into the
target nodes under the current posterior**. Not circular: the state definition
was given, not discovered.

Say this explicitly in the system prompt: spend credits where uncertainty affects
the intervention choice, not where it affects coverage.

---

## 6. `infer.py` — posterior over structure

For each ordered pair (i, j), maintain `P[i,j] = [p_act, p_rep, p_none]` for the
hypothesis "j regulates i". Start uniform, or with a sparse prior
(`p_none` = 0.8) since real networks are sparse.

**Update after each experiment that perturbs j and reads i:**

Each hypothesis predicts a different change in i:
- j activates i → clamping j to zero makes i fall, clamping j high makes i rise
- j represses i → the opposite
- no edge → i does not move

Score the observed change against each prediction under the Gaussian noise model
(same sigma as the simulator), then update multiplicatively and renormalize:

```python
def update(P, i, j, observed_delta, predicted):   # predicted = {act, rep, none}
    like = np.array([gauss_pdf(observed_delta, predicted[h], SIGMA)
                     for h in ("act", "rep", "none")])
    P[i, j] = normalize(P[i, j] * like)
    P[i, j] = np.clip(P[i, j], FLOOR, 1.0)        # FLOOR ~0.02
    P[i, j] = normalize(P[i, j])
```

Three numbers per edge, multiply and renormalize. Runs instantly.

**The floor is not optional.** Edges are treated as independent, but an indirect
path j → k → i produces the same signal as a direct edge j → i. Without a floor,
repeated indirect evidence drives a false edge to probability ~1.0 and the agent
becomes confidently wrong. Clipping at ~0.02 keeps every hypothesis revivable.

**Time series is what breaks the direct/indirect tie** — i responds on its own
ln2/gamma_i, and anything downstream lags behind it. Weight the likelihood by
response ordering when time-series data is available for that perturbation.

**Most likely network** = argmax per edge. **Sampling a network** = draw each edge
independently from its own posterior. That is what `plan.py` consumes.

### `score_candidates` — expected information gain

For each candidate experiment:
1. Sample ~10 networks from the current posterior.
2. Predict the outcome of the candidate under each.
3. Score by **spread of predicted outcomes** — high disagreement means the
   experiment discriminates between hypotheses that are still live.
4. Weight by relevance: edges on paths into `g0`/`g1` under the current posterior
   count more than peripheral ones.
5. Divide by credit cost, so a 4-credit time series must earn its price.

Return the ranked list to the agent. The agent decides; this just gives it numbers
to decide from.

---

## 7. `plan.py` — robust intervention

1. **Enumerate candidates:** all single clamp_zero, single clamp_high, and all
   pairs. With 12 nodes that is ~12 + 12 + 132 — runs on sampled networks, costs
   nothing.
2. **Sample ~20 networks** from the posterior.
3. **Simulate each candidate** from the fault state on each sampled network.
4. **Score by fraction of sampled networks in which it reaches the target basin**,
   tie-broken by smallest intervention set.
5. Return the top candidate for `apply_intervention`.

Why robustness: the map is never perfect under budget, and an intervention optimal
for the single best-fit network can fail outright if one repressor edge was missed.
Scoring across samples asks "does this work in most worlds consistent with what I
know?" instead of "does this work in the one world I happen to believe in?".

**The transient-release test.** After a successful intervention, release the clamp
and keep integrating. If the system stays in the target attractor, the push did not
need to be permanent — its own feedback holds it. Show this. It is the core
point and it is the strongest single moment available.

---

## 8. `truth.py` — two scores, both for display only

- **`f1_global`** — over all 132 possible signed directed edges. Sign must match;
  a correct edge with the wrong sign counts as a false positive, since it sends the
  intervention the wrong way.
- **`f1_decision`** — same metric restricted to edges on true paths into `g0`/`g1`.
  Computable here because this module has ground truth; **never exposed to the
  agent.**

Showing both is the point:

> Global F1 0.62 — it never mapped the whole system.
> F1 on the edges that control the switch: 0.91. It spent its budget where it
> mattered.

That reframes the incomplete map from a weakness into the thesis.

Why F1 and not accuracy: 132 possible edges, ~15–20 real. An agent that claims
nothing is ~88% "accurate".

---

## 9. `ui.py` — built last, ~30 minutes

Four panels, all rendered from the event log. **Streamlit** unless there is a strong
reason otherwise — networkx + matplotlib for the graph, no frontend code.

1. **Network graph filling in.** Inferred vs true edges: correct green, wrong red,
   not-yet-found gray. **Edge opacity = posterior confidence**, so the graph visibly
   firms up as evidence accumulates instead of edges snapping on and off. Highest
   value panel by a distance.
2. **Accuracy vs credits spent.** Two agent lines (`f1_global`, `f1_decision`) plus
   the baseline. The baseline needs no LLM calls, so compute it up front and draw it
   immediately — the agent's lines then grow toward and past a visible target.
3. **Reasoning, streaming as text.** Nearly free, already in the log, and it is what
   makes this read as an agent rather than a script.
4. **Before/after system state.** Two bar charts of node signals, fault vs target.

**Skip:** animated transitions, custom styling, interactive panels beyond a seed
picker, anything with a build step. No React.

---

## 10. Build order with checkpoints

| Time | Work | Checkpoint |
|---|---|---|
| 12:00–12:30 | Anthropic tool-calling loop, one trivial tool, event log skeleton | Agent calls a tool and the call is logged |
| 12:30–13:30 | `sim.py`: toggle-switch network, Hill dynamics, noise, perturbations | Both attractors verified stable; clamp_zero changes the steady state |
| 13:30–14:15 | `tools.py` + credit accounting + `truth.py` both scores | Tools callable; refusal string returned at zero credits |
| 14:15–15:00 | `infer.py`: posterior update + `score_candidates` | Both F1s rise when fed scripted experiments; posterior sharpens |
| 15:00–16:00 | Full agent loop, system prompt, context summarization | A complete discovery run finishes under 3 minutes |
| 16:00–16:45 | `plan.py`: robust intervention + apply + transient release | End-to-end run reaches the target attractor |
| 16:45–17:15 | `ui.py` | Four panels render from the log |
| 17:15–18:00 | Rehearse, record backup video, fix the one thing that breaks | Video exists |

**Cut order if behind:** UI panels 4 → 3 → 2 (never the graph) → the race baseline →
the relevance weighting in `score_candidates` (keep plain information gain) → the
`double` and `time_series` tools. **Never cut the intervention ending** — it is the
payoff and the answer to "so what?".

**If the posterior is eating time at 15:00:** fall back to a point estimate with a
crude confidence number. The sampling in `plan.py` still works, just less
principled. Do not let it block the agent loop.

---

## 11. Demo runsheet (2 minutes, 20:00)

1. **First 10 seconds — the result, not the method.** Before/after: system stuck in the
   fault state, then the system in the target state. "An AI agent did this without
   being told how the system works."
2. **The setup.** Hidden network, 12 nodes, synthetic names so nothing is recalled
   from training, 20 credits. Judge picks the seed.
3. **Run it live.** Graph fills in and firms up, reasoning streams, the agent spends
   4 credits on a time series and says why. Point at the baseline line going nowhere:
   *it cannot even afford to look at every node once.*
4. **The two F1 lines.** Global stalls, decision-relevant climbs. "It never mapped
   the whole system — it mapped what it needed."
5. **The intervention.** It plans on its own incomplete map, spends real credits,
   applies it. **If it fails, that is the best moment — let it.** The agent diagnoses
   why and replans.
6. **Transient release.** The push is removed and the system stays in target state.
7. **Close.** Twenty experiments instead of thousands. Every real-world experiment costs
   real money and weeks, and this loop is domain-agnostic — swap the simulator for a
   real system behind the same tool interface.

---

## 12. Known traps

- **Agent loops on free tools** → the `MAX_TURNS` cap. Most likely live failure.
- **Parallel tool blocks desync the credit count** → decide explicitly whether to
  charge each block or enforce one experiment per turn.
- **`parameters` instead of `input_schema`** in tool definitions → silent schema
  rejection. Anthropic-specific.
- **Model too slow for the demo** → default `claude-sonnet-5-5`; test
  `claude-opus-5-5` in rehearsal only, and keep `claude-haiku-5-5` for cheap
  smoke tests while debugging the loop.
- **Run too slow** → cap credits at 20, one budgeted action per turn, summarize
  history. Design for under 3 minutes.
- **Random network isn't bistable** → the toggle-switch core, verified at generation.
- **Posterior goes overconfident on a false edge** → the probability floor. Indirect
  paths look exactly like direct edges to an independent-edge model.
- **Noise model mismatch** → `infer.py` must use the same sigma the simulator uses.
  Export it from one place; do not hardcode it twice.
- **Agent optimizes F1 instead of the decision** → say so explicitly in the system
  prompt, and never expose `f1_decision` to the agent.
- **Locally right, globally wrong.** Because edges saturate, a map fitted from
  experiments near the fault state can mispredict behaviour near the target
  state. If the first intervention fails, this is the honest explanation — and a
  good one.
- **Deciding at 16:45 to make the UI look nice.** Don't.

---

## 13. One-line framing for judges

> It maintains a posterior over network structure and plans interventions that are
> robust across the networks still consistent with its data — rather than optimal
> for a single point estimate it has no right to trust.

Honest about what it is: active learning / optimal experimental design. Nothing is
trained; the LLM is used as-is to decide and interpret, while the statistics are
done in numpy. That hybrid split is deliberate — pure LLM agents lose to classical
methods at experiment design (ICML 2025), and this adopts the hybrid the critics
proposed.

The model behind it is swappable by env var — the loop, the tools and the
statistics are provider-agnostic, and the LLM is one component rather than the
system.
