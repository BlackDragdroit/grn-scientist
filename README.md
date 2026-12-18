# GRN Scientist

An AI agent that acts as an autonomous scientist: it uncovers a hidden gene regulatory
network by designing its own experiments on a limited budget, then uses the network to
plan and verify an intervention that moves the cell from a disease state to a healthy one.

**Loop:** discover → intervene → verify, with no human in between.

Built solo at Cursor Hackathon Vienna, 18 Dec 2026.

## Setup

```bash
uv sync
cp .env.example .env      # add your xAI API key
uv run python scripts/smoke_grok.py
```

## Run

```bash
uv run streamlit run src/grn_scientist/app.py
```

## Layout

| Path | What |
|---|---|
| `src/grn_scientist/simulation.py` | Hidden network: Hill-function ODEs, toggle-switch core, noise, perturbations |
| `src/grn_scientist/tools.py` | Tools exposed to the LLM; budget enforced here |
| `src/grn_scientist/inference.py` | Network fitting and candidate-experiment scoring (classical) |
| `src/grn_scientist/agent.py` | Grok tool-calling loop and history summarization |
| `src/grn_scientist/baseline.py` | Naive knock-out-everything strategy for the race |
| `src/grn_scientist/scoring.py` | Inferred network vs ground truth: precision / recall / F1 |
| `src/grn_scientist/app.py` | Streamlit demo UI |
| `docs/BRIEFING.md` | Full plan, biology, math, demo design |

## Prior art

- BioDiscoveryAgent (Stanford/UCSF)
- PerTurboAgent (Regev lab)
- *LLMs for Experiment Design in Scientific Domains: Are We There Yet?* (ICML 2025)
