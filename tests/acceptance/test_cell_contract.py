"""Contract for gene_agent/cell.py: noise-free true trajectories for the cell animation (#23).

Display only. The agent never sees it: no agent-side module imports it, it takes no rng,
and it never touches State.rng, so a run is identical with or without the animation.
"""

from __future__ import annotations

import pathlib
import re
import time

import numpy as np
import pytest

cell = pytest.importorskip("gene_agent.cell")
from gene_agent import sim
from gene_agent.tools import State

ROOT = pathlib.Path(__file__).resolve().parents[2]

# (seed, clamps, expected success on the real network), measured on the real networks today.
CASES = [
    (3, {2: sim.X_MAX}, True),
    (9, {10: sim.X_MAX}, True),
    (3, {9: sim.X_MAX}, False),
]


@pytest.fixture(scope="module")
def nets():
    return {seed: State(seed=seed).net for seed in {c[0] for c in CASES}}


def _frames(net, clamps):
    return cell.frames(net, clamps)


def test_shape_and_phases(nets):
    out = _frames(nets[3], {2: sim.X_MAX})
    t, x, prod, phase = (out[k] for k in ("t", "x", "production", "phase"))
    T = len(t)
    assert T >= 60
    assert np.asarray(x).shape == (T, 12) and np.asarray(prod).shape == (T, 12)
    assert np.all(np.diff(t) > 0)
    assert set(phase) == {"before", "clamped", "released"}
    first = {p: phase.index(p) for p in ("before", "clamped", "released")}
    assert first["before"] < first["clamped"] < first["released"]
    assert np.all(np.asarray(prod) >= 0)


def test_starts_in_fault_state_and_holds_clamps(nets):
    net = nets[3]
    out = _frames(net, {2: sim.X_MAX})
    x = np.asarray(out["x"])
    assert np.allclose(x[0], sim.fault_state(net), atol=1e-6)
    clamped = [i for i, p in enumerate(out["phase"]) if p == "clamped"]
    assert np.allclose(x[clamped, 2], sim.X_MAX, atol=1e-6)


@pytest.mark.parametrize(("seed", "clamps", "held"), CASES)
def test_matches_the_real_intervention(nets, seed, clamps, held):
    net = nets[seed]
    out = _frames(net, clamps)
    real = sim.intervene(net, clamps)
    assert real["success"] is held
    assert out["success"] is held
    assert np.allclose(np.asarray(out["x"])[-1], real["released_after"], atol=0.15)


def test_noise_free_deterministic_and_rng_untouched(nets):
    s = State(seed=3)
    before = s.rng.bit_generator.state
    a = _frames(s.net, {2: sim.X_MAX})
    b = _frames(s.net, {2: sim.X_MAX})
    assert a["x"] == b["x"]
    assert s.rng.bit_generator.state == before


def test_fast(nets):
    t0 = time.time()
    _frames(nets[9], {10: sim.X_MAX})
    assert time.time() - t0 < 0.5


def test_display_only_never_imported_by_the_agent_side():
    pattern = re.compile(r"^\s*(from\s+gene_agent(\.cell|\s+import\s+[^\n]*\bcell\b)|import\s+gene_agent\.cell)",
                         re.MULTILINE)
    for name in ("agent.py", "tools.py", "infer.py", "plan.py"):
        src = (ROOT / "gene_agent" / name).read_text(encoding="utf-8")
        assert not pattern.search(src), f"{name} imports the display-only cell module"
