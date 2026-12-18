"""Acceptance contract for gene_agent/infer.py (controller-owned).

Skipped until infer.py defines posterior. Run: uv run pytest tests/acceptance -q

Interface under test:
    PRIOR = (0.1, 0.1, 0.8), FLOOR ~ 0.02          channel order: act, rep, none
    posterior(history, n) -> P (n, n, 3)            pure function of state.history
    sample_networks(P, rng, k) -> (k, n, n) int     each edge drawn from its own row
    score_candidates(P, rng, k=10) -> list[dict]    keys tool, args, cost, score; best first
Tools get_beliefs and score_candidates are free. SIGMA is imported from sim, never redefined.
"""

import inspect
import json
import time

import numpy as np
import pytest

from gene_agent import sim, tools
from gene_agent.tools import State, run_tool
from gene_agent.truth import f1_global, most_likely

infer = pytest.importorskip("gene_agent.infer")
if not hasattr(infer, "posterior"):
    pytest.skip("infer.py not implemented yet", allow_module_level=True)

N = 12
SEEDS = [0, 1, 2]


def scripted(seed):
    """Baseline x3, then clamp_zero and clamp_high on every non-target node."""
    s = State(seed=seed, credits=10_000)
    for _ in range(3):
        run_tool(s, "measure_steady_state", {"rationale": "r"})
    for j in range(2, N):
        for t in ("clamp_zero", "clamp_high"):
            run_tool(s, t, {"node": f"g{j}", "rationale": "r"})
    return s


@pytest.fixture(scope="module")
def runs():
    return {seed: scripted(seed) for seed in SEEDS}


def test_sigma_comes_from_sim_only():
    src = inspect.getsource(infer)
    assert "SIGMA =" not in src and "SIGMA=" not in src
    assert "sim.SIGMA" in src or "from gene_agent.sim import" in src


def test_prior_is_sparse_and_normalised():
    P = infer.posterior([], N)
    assert P.shape == (N, N, 3)
    off = ~np.eye(N, dtype=bool)
    assert np.allclose(P[off], infer.PRIOR)
    assert np.allclose(P.sum(-1)[off], 1.0)


def test_floor_keeps_every_hypothesis_alive(runs):
    for s in runs.values():
        P = infer.posterior(s.history, N)
        off = ~np.eye(N, dtype=bool)
        assert np.all(P[off] >= infer.FLOOR - 1e-9)
        assert np.allclose(P.sum(-1)[off], 1.0)


def test_visible_direct_edges_get_the_right_sign(runs):
    """A true edge j->i whose clamp_zero visibly moves i the expected way must be learned."""
    hits = total = 0
    for s in runs.values():
        W, P = s.net.W, infer.posterior(s.history, N)
        f = sim.fault_state(s.net)
        for i in range(N):
            for j in range(2, N):
                if W[i, j] == 0:
                    continue
                d = sim.steady_state(s.net, f, {j: 0.0})[i] - f[i]
                if abs(d) > 4 * sim.SIGMA and np.sign(-d) == W[i, j]:
                    total += 1
                    hits += int(most_likely(P, N)[i, j] == W[i, j])
    assert total >= 5
    assert hits / total >= 0.7, f"{hits}/{total} visible direct edges learned"


def test_posterior_beats_the_prior(runs):
    scores = [f1_global(most_likely(infer.posterior(s.history, N), N), s.net.W)
              for s in runs.values()]
    assert np.mean(scores) >= 0.3, scores


def test_sampling_follows_the_posterior():
    P = infer.posterior([], N)
    P[3, 5] = [0.7, 0.2, 0.1]
    a = infer.sample_networks(P, np.random.default_rng(0), 4000)
    b = infer.sample_networks(P, np.random.default_rng(0), 4000)
    assert a.shape == (4000, N, N) and np.array_equal(a, b)
    assert set(np.unique(a)) <= {-1, 0, 1} and not np.any(a[:, np.arange(N), np.arange(N)])
    assert abs(np.mean(a[:, 3, 5] == 1) - 0.7) < 0.03
    assert abs(np.mean(a[:, 3, 5] == -1) - 0.2) < 0.03


def test_score_candidates_shape_and_order(runs):
    P = infer.posterior(runs[0].history, N)
    out = infer.score_candidates(P, np.random.default_rng(0))
    assert out and all({"tool", "args", "cost", "score"} <= set(c) for c in out)
    scores = [c["score"] for c in out]
    assert scores == sorted(scores, reverse=True) and all(np.isfinite(scores))
    names = {(c["tool"], c["args"].get("node")) for c in out}
    assert ("clamp_zero", "g5") in names and ("clamp_high", "g5") in names
    assert not any(c["args"].get("node") in ("g0", "g1") for c in out)


def test_belief_tools_are_free_and_compact(runs):
    s = scripted(0)
    before = s.credits
    for name in ("get_beliefs", "score_candidates"):
        out = run_tool(s, name, {})
        assert not out.is_error, out.content
        assert len(json.dumps(out.content)) < 2500, f"{name} result too long"
    assert s.credits == before


def test_fast_enough(runs):
    hist = runs[0].history
    t0 = time.perf_counter()
    P = infer.posterior(hist, N)
    t1 = time.perf_counter()
    infer.score_candidates(P, np.random.default_rng(0))
    t2 = time.perf_counter()
    assert t1 - t0 < 0.5, f"posterior {t1 - t0:.2f}s"
    assert t2 - t1 < 3.0, f"score_candidates {t2 - t1:.2f}s"


def test_no_ground_truth_reaches_the_agent():
    src = inspect.getsource(infer) + inspect.getsource(tools)
    assert "truth" not in src.replace("ground truth", ""), "agent-side code must not import truth"
