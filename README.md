# GRN Scientist

A cell with 12 genes is stuck in the wrong state. The links between those genes are hidden. An AI agent gets 20 credits, designs its own experiments, and has to find a treatment that flips the cell and keeps it flipped after the treatment is released.

The agent chooses and explains. Every measurement, fit, and simulation is done in code.

> **Demo video (< 2 min):** [recordings/final.mp4](recordings/final.mp4) — narrated walkthrough covering why real wet-lab assays require a 20-credit budget and how the agent discovers, plans, flips, and holds the healthy state on seed 3.

The pictures below come from one recorded run, seed 3. The gold numbers on each picture match the notes beside it.

![The cell starts in the disease state, with g0 high, g1 low, and no known links](assets/readme/opening.png)

## What the screen is showing

Three panels, three different jobs.

| Panel | What it is |
|---|---|
| Left | What the agent believes. Arrows appear only after experiments. Gold nodes are `g0` and `g1`. |
| Middle | The real cell. Particles follow the hidden links. The agent never sees this panel. |
| Right | Credits left, the current `g0` and `g1` levels, and the reason for the step on screen. |

`g0` and `g1` repress each other, so the cell has two stable states. **Disease** is `g0` high and `g1` low. **Healthy** is the reverse. A treatment counts only if the healthy state is still there after the clamp is removed.

Two experiments show up by name on the graph:

- **Knockout** forces one gene to 0 for that experiment. It costs 2 credits.
- **Overexpression** forces one gene high, to 4, for that experiment. It also costs 2 credits.

The next experiment always starts again from the disease state. Nothing carries over except what the agent learned.

## A knockout that does not cure

![Knockout of g8 leaves the cell in the disease state](assets/readme/knockout.png)

Early on, the agent probes. Here it knocks out `g8`, because `g8` was high and might have been holding `g0` up. The pale ring marks the gene being forced. The cell stays red, and `g0` stays high. That result still matters: the agent can drop a guess and spend the next credits somewhere else.

The sentence on the right is the reason written *before* the measurement came back. It is a hypothesis, so a later step can be checked against it.

## The flip

![Overexpressing g2 turns the cell green while the clamp is held](assets/readme/overexpress.png)

After several probes that did not flip the switch, the agent overexpresses `g2`. The ring on `g2` is the clamp. While `g2` is held high, the real cell turns green: `g0` falls to 0.17 and `g1` rises to 3.77.

The agent did not know that outcome in advance. Its note says `g2` was a top untested candidate, and that raising it *may* lower `g0`. The measurement is what confirmed the flip.

On the belief graph, blue arrows are links the agent currently thinks activate, and orange arrows are links it thinks repress. Fainter lines are less certain. A triangle on a node means that gene moved up or down.

## Let go

![After release the cell stays green, with g0 at 0.40 and g1 at 3.30](assets/readme/held.png)

A flip that lasts only while the gene is forced is not a cure. The agent applies the same treatment, overexpression of `g2`, then releases it. Applying the treatment costs 3 credits.

The label under the cell says **released**. The cell stays green. After release the levels are `g0` 0.40 and `g1` 3.30. The healthy state held.

The simulation the agent ran on its own beliefs was unsure. The real cell is the check that counts.

## The reveal

![The hidden network is graded green, red, and dashed, and the run is marked HELD](assets/readme/reveal.png)

Only at the end does the graph show the hidden network.

- **Green** arrows were right.
- **Red** arrows had the wrong sign.
- **Dashed** arrows were missed.

In this network, `g2` represses `g0`. That repression is the lever that flipped the switch. The agent needed that lever more than a perfect map of every arrow. **HELD** means the treatment worked and the cell stayed healthy after release.

## Credits

The budget is 20. A refused experiment comes back as a message, and the agent can choose again.

| Action | Credits | What it does |
|---|---:|---|
| Measure | 1 | Read every gene, without changing the cell |
| Knockout | 2 | Force one gene to 0, then read the settled levels |
| Overexpression | 2 | Force one gene high, then read the settled levels |
| Double knockout or overexpression | 3 | Force two genes at once |
| Time series | 4 | Watch the genes move over time after a perturbation |
| Apply treatment | 3 | Hold the chosen clamp, then release it and see whether the cure stays |

Planning, scoring, and writing the report cost no credits. They still take a turn.

## Watch it

```powershell
uv sync
copy .env.example .env
```

Put your Anthropic API key in `.env`, then check that the key and the network work:

```powershell
uv run python scripts/smoke_claude.py
```

Start the projector and open [http://127.0.0.1:8600/](http://127.0.0.1:8600/):

```powershell
uv run python scripts/serve_live.py
```

**New run** starts the agent on a fresh case and the page follows it live. **Watch again** starts from the disease cell. **Follow live** continues from the step on screen. Space pauses, the arrow keys step, and `L` switches light mode.

To run the agent from a terminal, with the page following the newest log:

```powershell
uv run python -m gene_agent.run --seed 3 --pace 1.5
```

If the projector page misbehaves, the Streamlit view is the fallback:

```powershell
uv run streamlit run gene_agent/ui.py
```

## Layout

| Path | What |
|---|---|
| `gene_agent/sim.py` | Network generation, the gene dynamics, and perturbations |
| `gene_agent/infer.py` | Beliefs about the hidden links, updated from the experiments |
| `gene_agent/plan.py` | Treatment choice under uncertainty |
| `gene_agent/tools.py` | Experiments and the credit budget |
| `gene_agent/agent.py` | The agent loop |
| `gene_agent/cell.py` | Display-only animation of the real cell |
| `gene_agent/log.py` | Event log |
| `web/` | Projector page, rendered from the log |
| `scripts/serve_live.py` | Serves the page on port 8600 |
| `docs/SCIENCE_NOTES.md` | The science the code has to get right |
| `docs/BUILD_PLAN.md` | Build order and the decisions already made |

## Prior art

- BioDiscoveryAgent (Stanford/UCSF)
- PerTurboAgent (Regev lab)
- *LLMs for Experiment Design in Scientific Domains: Are We There Yet?* (ICML 2025)
