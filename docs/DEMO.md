# Demo script

Target length: 3 minutes. Rehearse at about 17:15, then record the backup video.

## Setup (before going on stage)

The browser full screen on the animated view, and a terminal beside it (or on a second screen).

```powershell
uv run python scripts/serve_live.py
```

Open http://localhost:8600 and press F11. Fallback view if the page misbehaves:
`uv run streamlit run gene_agent/ui.py` (http://localhost:8501). Both follow the newest log.

Check: `uv run python scripts/smoke_claude.py` prints OK (API key and network work).
Have the fallback ready: `runs/review-seed3.jsonl` (seed 3, held, 16 credits).

## Run

```powershell
uv run python -m gene_agent.run --seed 3 --pace 1.5
```

If the API or Wi-Fi fails:

```powershell
uv run python scripts/replay.py runs/review-seed3.jsonl --interval 3
```

Keys on the animated view: `L` light mode (if the projector washes out dark colors),
`Space` pause, arrow keys step.

## What to say

1. **Problem (20 s).** A hidden network of 12 nodes. Two of them, g0 and g1, form a switch.
   It is stuck in the wrong state (g0 high, g1 low). Each experiment costs credits, and the
   budget is 20. Goal: find an intervention that flips the switch *and keeps it flipped after
   we let go*. The agent never sees the network.
2. **Watch it work (90 s).** Each step on the graph:
   - the agent clamps a node
   - nodes respond (▲/▼)
   - its belief about the arrows updates
   - the caption shows its hypothesis and what would refute it

   Point out the misses: it doesn't flail, it asks the planner. The planner tests every
   candidate on 20 networks sampled from the agent's beliefs. The agent then confirms the top
   pick with a cheap 2-credit experiment before spending 3 credits on the real intervention.
3. **The ending (30 s).** Point at the cell. It starts sick red. The intervention clamps g2
   high, the cell tips green partway through the clamp, then the clamp is released and it stays
   green: "HELD". The g0/g1 bars show the same thing in numbers.
4. **The reveal (20 s).** The graph switches to graded view by itself. On seed 3 the edge that
   matters, g2 represses g0, is green (correct). The red arrows out of g2 are downstream effects
   it counted as direct edges; it never needed to resolve them to flip the switch. It never
   mapped the whole network (global F1 is low on purpose), but it found the lever. That's what a
   scientist with a budget does.
5. **Numbers (20 s).** See below. Close on: "the LLM decides and explains; every fit, score and
   simulation is numpy."

## Numbers we can stand behind (measured today)

- **Real agent (Claude Sonnet 5.5):** the intervention held in **11 of 13** runs since the
  confirm-before-apply fix. Over the whole day, 17 of 20. 6-20 credits of 20, 9-40 s per run.
  The demo seed (3) held on its last 4 runs.
- **Planner on its own:** naive discovery (clamp every node to zero), then the robust planner,
  held on 7 of 8 seeds offline. Before the planner used observed flips, it held on 3 of 8.
  The agent reaches the same result with fewer credits and explains each step.
- **Experiment choice:** following the agent's scorer gives global F1 0.40 against naive 0.30
  on 6 seeds. Decision F1 is a tie (0.41 against 0.40).
- **Hard case:** seed 9 has a single working lever out of 20 clamps. With the phase hints it
  held 1 of 2 times. Whether the planner surfaces the lever depends on which nodes were probed
  first. Good answer if asked: one lever in twenty is where a sharper posterior matters most.

Don't claim the agent beats naive on success rate. Claim efficiency, robustness under
uncertainty, and that each decision is explained.

## Hard rules on stage

- Never apply a clamp by hand, and never edit the log.
- If a live run fails, say so and show the replay. A failure is honest; a doctored run is not.
