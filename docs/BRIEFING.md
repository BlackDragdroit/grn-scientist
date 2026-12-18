# Project briefing: Autonomous scientist for gene regulatory networks

Hand this to a Claude Code session at the start. It contains the full plan, the
biology, the math, the demo design and the known pitfalls.

---

## 1. Context

**Event:** Cursor Hackathon Vienna (SpaceXSI), 18 Dec 2026, WU Library & Learning
Center.
**Build window:** 12:00–18:00 (six hours). Judging 18:00–19:30. Demos + winners 20:00.
**Entrant:** solo.
**Provided credits:** Grok models, Cursor, Grok Bot, Mazed.
**Theme (from the event page):** AI agents that use tools, organize information and
carry out entire processes autonomously. Working agents, not pitch decks. Named
fields include life sciences and biology.
**Judging criteria:** not published in advance.

Goals, in order: win; produce a portfolio piece; something interesting to business
or research.

---

## 2. The project in one paragraph

An AI agent that acts as an autonomous scientist. It is given access to a simulated
cell containing a hidden gene regulatory network. It must uncover how the genes are
wired by designing its own experiments — knockouts, overexpression, time series —
under a limited experiment budget. Once it has reconstructed the network, it uses
that map to plan the smallest intervention that moves the cell from a "disease"
state to a "healthy" state, and then verifies that intervention in the simulation.
The full loop is **discover → intervene → verify**, with no human in between.

Submitted one-liner:

> An AI agent that acts as an autonomous scientist: it uncovers a hidden gene
> regulatory network by designing its own experiments on a limited budget, then uses
> the network to plan and verify an intervention that moves the cell from a disease
> state to a healthy one.

---

## 3. Architecture

**No model training.** This is an existing LLM (Grok) + tools + a loop.

- **The LLM is the "scientist".** It forms hypotheses, interprets outcomes, decides
  what to do next, and explains its reasoning in natural language.
- **Tools are plain Python functions** exposed to the model via tool calling.
- **The LLM does no arithmetic.** LLMs are bad at numbers and good at deciding and
  interpreting; classical algorithms are the opposite. All fitting, scoring and
  simulation happens in Python.
- **The budget is enforced in code, not in the prompt.** The agent cannot talk its
  way past it.

Loop skeleton:

```python
messages = [{"role": "system", "content": GOAL_AND_RULES}]
while budget_remaining and not agent_done:
    reply = llm.chat(messages, tools=TOOLS)
    result = run_tool(reply.tool_name, reply.args)   # budget check lives in here
    messages.append(result)
```

---

## 4. The biology, enough to build it correctly

### 4.1 Why a gene behaves like a circuit element

A gene has two functionally separate parts on the DNA:

- **Coding region** — transcribed to mRNA, translated to protein. The **output**.
- **Regulatory region** (promoter + enhancers) — codes for nothing. It is a set of
  short sequence motifs (~6–20 bp) where other proteins can bind. The **input**.

A **transcription factor (TF)** is a protein with a DNA-binding domain that
recognizes such a motif. The edge A → B is physical: gene A is transcribed →
protein A is produced → it diffuses through the cell → it binds a motif in B's
regulatory region → B's transcription rate changes.

- **Activator:** recruits RNA polymerase / Mediator → rate up.
- **Repressor:** blocks the polymerase, **or** recruits corepressors that compact
  the local chromatin → rate down.

### 4.2 Why the response is sigmoid (derivation)

One TF X binding one site D:

```
X + D  ⇌  XD ,   K = [X][D] / [XD]
f = [XD] / ([D] + [XD]) = [X] / (K + [X])
```

That is a hyperbola — saturating, but with no threshold.

With cooperativity (TF acts as a dimer/tetramer, or adjacent bound TFs stabilize
each other), treat n molecules as binding effectively together:

```
nX + D  ⇌  XnD ,   K^n = [X]^n [D] / [XnD]
f = [X]^n / (K^n + [X]^n)          <-- Hill function
```

For n > 1 this is sigmoid: nearly off below K, nearly on above K, sharpening as n
grows. **Cooperativity is what turns a dial into a gate.**

Caveats to keep in mind:
- Cooperativity is common but **not universal**; n = 1 is a legitimate case.
- It is **not** restricted to copies of the same TF — different TFs bind
  cooperatively, which is how an enhancer integrates several signals.
- n is an **effective fitted parameter**, not a molecule count. Real values are
  often non-integer (e.g. 1.8).

Combining inputs at one promoter gives logic: two activators both required = AND,
either sufficient = OR, activator + repressor = AND NOT.

### 4.3 Dynamics and where time constants come from (derivation)

```
d[B]/dt = β · f([A])  −  γ[B]
```

Production (max rate β times occupancy) minus removal (γ = degradation + dilution
by cell growth).

**Steady state:** set derivative to 0 → `[B]* = β·f([A]) / γ`

**Response time:** for a step from zero with f held constant, β' = β·f:

```
[B](t) = (β'/γ)(1 − e^(−γt))
half of steady state:  1 − e^(−γt) = 1/2  →  t½ = ln2 / γ
```

**β drops out.** Stronger production gives a higher level, not a faster one. Speed
is set entirely by removal. On top of this sits a real dead time (transcription +
translation + folding, minutes) before anything appears at all.

### 4.4 What the experiments actually manipulate

**Critical for the simulation design:** you cannot bind or unbind a protein at a
specific promoter. The lever is **how much of that protein exists in the cell**.

- **Knockout:** disable the gene → no protein made → concentration → 0 → all of its
  target sites sit empty. Structurally this deletes the node *and every edge leaving
  it*; what regulates that gene becomes irrelevant.
- **Overexpression:** force concentration high → its target sites sit saturated.
  This clamps the node regardless of its own inputs.

So the agent sets `[X]`, and the Hill function translates concentration into
occupancy. State variables in the simulation are **concentrations**; binding events
are already averaged into f.

### 4.5 Why perturbation beats observation

Observing that genes move together gives correlation. Forcing a node and watching
what follows gives direction. That is why knockout and overexpression are the right
primitives.

**Direct vs indirect edges:** if A → B → C, knocking out A changes both B and C.
Only a **time series** separates them: B moves first on its own ln2/γ_B, and C lags
behind it. This is why the time-series experiment must cost more budget than an
endpoint measurement — it buys causal ordering.

### 4.6 Why the nonlinearity is the whole difficulty

If every edge were linear, the network would be a matrix solvable by linear algebra
from a handful of perturbations, and no agent would be needed. Because edges
saturate, a perturbation only informs you about the network **near the current
operating point**. A gene that looks disconnected may simply be sitting in a
saturated regime. This is the honest answer to "why isn't this just regression?"

### 4.7 Cell states are attractors

The network is a dynamical system with **attractors** — stable configurations it
settles into and stays in. "Disease" = stuck in the wrong attractor. The
intervention is a push large enough to cross into the healthy attractor's basin.

**Consequence:** the push can be **transient**. Once the system falls into the right
basin, its own feedback holds it there — the gene does not have to be suppressed
forever. This is exactly what reprogramming does (Yamanaka's four factors are
expressed transiently; the state change persists). Demonstrating release-and-hold is
a strong demo moment.

---

## 5. Simulation spec

For each gene i:

```
dx_i/dt = β_i · f_i(x) − γ_i · x_i
```

`f_i` combines the regulators of gene i:
- activator j contributes `x_j^n / (K^n + x_j^n)`
- repressor j contributes `K^n / (K^n + x_j^n)`
- combine multiplicatively for AND-like, normalized sum for OR-like

Perturbations:
- knockout(i): `β_i = 0`, `x_i → 0`
- overexpress(i): clamp `x_i = x_max`, bypass its own production

Realism to include (this is what makes a naive agent fail):
- measurement noise on readouts
- a dead time before a perturbation takes effect
- saturation / at least one strongly nonlinear edge
- optionally one hidden fault (a sensor that reads wrong, a gene that behaves
  non-monotonically)

**Guaranteeing bistability:** embed a toggle switch — two genes that mutually
repress each other. With n > 1 this reliably gives two stable attractors, which
become your disease and healthy states. Build the network around that core.

**Scoring:** edge-wise comparison of the inferred signed adjacency matrix against
ground truth. Precision / recall / F1, or AUROC on edge confidence. Report it live.

**Determinism:** fixed random seed, so the demo run is reproducible.

---

## 6. Tool surface

| Tool | Purpose | Budget cost |
|---|---|---|
| `list_genes()` | How many nodes, what they're called | free |
| `measure_steady_state()` | Current expression of all genes | cheap |
| `knockout(gene)` | Remove node + its outgoing edges, measure | medium |
| `overexpress(gene)` | Clamp node high, measure | medium |
| `time_series(perturbation, duration)` | Ordered response — separates direct from indirect | expensive |
| `score_candidates(hypothesis, candidates)` | Classical: rank which experiment is most informative | free |
| `fit_network(data)` | Build/update inferred network from all data so far | free |
| `simulate_intervention(set)` | Predict outcome on the *inferred* network | free |
| `apply_intervention(set)` | Run it on the *real* simulation, verify | expensive |
| `write_report()` | Final summary | free |

Note the split: `simulate_intervention` runs on the agent's own map (free, it's just
reasoning on its beliefs), `apply_intervention` runs on the hidden ground truth
(expensive, it's a real experiment).

---

## 7. Demo design

Three elements, decided in advance:

**1. The race.** Agent vs a naive strategy (knock out every gene one by one) with
the same budget. The hidden network fills in live for both, with a running accuracy
score against ground truth. The point: the agent recovers more of the network with
fewer experiments.

**2. Judge-controlled black box.** The judge sets the hidden network / parameters
via sliders or a seed before the run. Kills the "you knew the answer" objection.

**3. The memorization test.** Run with real gene names vs shuffled/synthetic names.
If performance is identical, the agent is genuinely discovering rather than
recalling a known network from training data. **The main demo must use synthetic or
shuffled names.** This is also a small research question in its own right and plays
well with judges who know the field.

**Payoff ending:** don't stop at the diagram. Finish with the intervention — compute
the minimal gene set from the discovered map, apply it, show the cell crossing to
the healthy attractor, then release the push and show it stays. That answers "so
what?" before anyone asks it.

**Opening 10 seconds:** show the before/after (cell stuck in disease state → cell in
healthy state) *first*, then explain how it got there. The weakest scored criterion
for this idea was "judge gets it in 30 seconds".

---

## 8. Pitfalls

- **Don't let the LLM compute.** It orchestrates; scipy/numpy calculate.
- **Hybrid, not LLM-only.** An ICML 2025 study found classical methods (linear
  bandits, GP optimization) consistently outperform pure LLM agents at experimental
  design, and proposed hybrids. Build the hybrid: LLM reasons, classical scoring
  ranks candidates. This is a *strength* in the pitch, not a concession.
- **Race against something credible.** If the baseline is only "random", a
  knowledgeable judge will ask about Bayesian optimization. Having the classical
  scorer inside the agent pre-empts this.
- **Watch context growth.** Summarize experiment history into a compact state; do
  not dump raw expression matrices into the prompt every turn.
- **Record a backup video at ~17:15** of a good full run.
- **Budget enforcement in code**, never only in the system prompt.

---

## 9. Prior art — know it, cite it, don't hide it

- **BioDiscoveryAgent** (Stanford/UCSF) — LLM in a closed loop designing genetic
  perturbation experiments. Different task: finds which genes matter for a
  phenotype, rather than reconstructing the full wiring.
- **PerTurboAgent** (Regev lab) — LLM agent designing iterative Perturb-seq
  experiments.
- **"LLMs for Experiment Design in Scientific Domains: Are We There Yet?"**
  (ICML 2025) — the classical-beats-LLM result above.

Framing: *"this builds on that line of work, with a different objective — full
network reconstruction under budget, plus the intervention step — and it adopts the
hybrid approach the critics proposed."* Never claim "first ever".

---

## 10. Rough timeline (12:00–18:00)

| Time | Work |
|---|---|
| 12:00–12:30 | Grok tool-calling loop working end-to-end on one trivial tool. Do this before anything else. |
| 12:30–13:30 | Simulation: network generator with toggle-switch core, Hill dynamics, noise, perturbation primitives |
| 13:30–14:45 | Tools: measurement, knockout, overexpression, time series, network fitting, scoring vs ground truth |
| 14:45–16:00 | Agent loop, budget enforcement, history summarization, classical candidate scorer |
| 16:00–16:45 | Intervention phase: plan on inferred map, apply, verify, transient-release test |
| 16:45–17:15 | UI: live network graph, accuracy curve, agent's reasoning, race against baseline |
| 17:15–18:00 | Rehearse demo, record backup video, fix the one thing that breaks |

Cut order if behind: UI polish first, then the race baseline, then the time-series
tool. Never cut the intervention ending — it's the payoff.

---

## 11. Likely judge questions

**"Why an LLM instead of Bayesian optimization?"**
It's a hybrid — classical scoring ranks candidate experiments, the LLM handles
hypothesis bookkeeping, ambiguous or contradictory outcomes, and produces a readable
explanation of its reasoning at every step. Pure LLM loses to classical methods;
pure classical can't explain itself or handle messy outcomes.

**"Is it just remembering known networks?"**
Run the shuffled-name test live.

**"Does this scale to real data?"**
Honest answer: this is a simulation with ~10–20 genes. Real screens have thousands,
and the bottleneck shifts to measurement quality and chromatin context. The loop
structure is what transfers.

**"What's it for?"**
Drug target discovery, predicting side effects before committing to a wet-lab
experiment, cell reprogramming. Every wet-lab experiment costs real money and weeks
of time — that's what the budget constraint models.

---

## 12. Where the circuit analogy breaks (if pushed)

- **No insulated wires.** TFs diffuse everywhere and reach every promoter.
  Specificity comes from sequence recognition, not isolation — so crosstalk is real.
- **It's noisy.** Transcription is bursty, molecule counts are small, identical cells
  give different numbers.
- **It's analog.** Rates, not bits.
- **The diagram is context-dependent.** Chromatin state determines whether a TF can
  physically reach a site, so the same DNA yields different wiring in a liver cell
  and a neuron. There is no single "the" gene network.
