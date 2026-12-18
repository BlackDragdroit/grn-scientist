# GRN Scientist

An AI agent that acts as an autonomous scientist: it uncovers a hidden gene regulatory
network by designing its own experiments on a limited budget, then uses the network to
plan and verify an intervention that moves the cell from a disease state to a healthy one.

**Loop:** discover → intervene → verify, with no human in between.

Built solo at Cursor Hackathon Vienna, 18 Dec 2026.

## Setup

```bash
uv sync
cp .env.example .env      # add your Anthropic API key
uv run python scripts/smoke_claude.py
```

## Run

```bash
uv run python -m gene_agent.run
uv run streamlit run gene_agent/ui.py
```

## Layout

| Path | What |
|---|---|
| `gene_agent/sim.py` | Network generation, ODE integration, perturbations |
| `gene_agent/truth.py` | Ground-truth scoring (global F1 + decision-relevant F1) |
| `gene_agent/infer.py` | Posterior over network structure from accumulated data |
| `gene_agent/plan.py` | Intervention planning under uncertainty |
| `gene_agent/tools.py` | Tool implementations + credit accounting |
| `gene_agent/agent.py` | The LLM loop |
| `gene_agent/log.py` | Structured event log |
| `gene_agent/ui.py` | Renderer over the log |
| `gene_agent/run.py` | Entrypoint |
| `docs/SCIENCE_NOTES.md` | The science the code must get right |
| `docs/BUILD_PLAN.md` | Build order and decisions |

## Prior art

- BioDiscoveryAgent (Stanford/UCSF)
- PerTurboAgent (Regev lab)
- *LLMs for Experiment Design in Scientific Domains: Are We There Yet?* (ICML 2025)
