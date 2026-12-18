"""Acceptance contract for gene_agent/sim.py (owned by the controller; do not edit to make it pass).

Skipped until sim.py defines generate_network. Run: uv run pytest tests/acceptance -q

Interface under test:
    SIGMA, X_MAX, DEAD_TIME                       module constants (SIGMA defined only here)
    Network(n_nodes, W, beta, gamma, K, n_hill)   W[i, j] = effect of j on i, in {-1, 0, +1}
        .saturated_edge: tuple[int, int]          (i, j): an edge invisible from the fault state
    generate_network(rng, n_nodes=12) -> Network  bistable toggle core on g0/g1, verified
    fault_state(net) / target_state(net)          noise-free attractors (g0 high / g1 high)
    steady_state(net, x0, clamps=None)            noise-free, integrated to convergence
    measure(net, rng, clamps=None)                fresh from the fault state, plus noise
    time_series(net, rng, clamps, duration)       -> (t, X); clamps act only after DEAD_TIME
    intervene(net, clamps) -> {"before", "after", "released_after", "success"}
clamps: dict[int, float], node index -> held level (0.0 = clamp_zero, X_MAX = clamp_high).
"""

import time

import numpy as np
import pytest

sim = pytest.importorskip("gene_agent.sim")
if not hasattr(sim, "generate_network"):
    pytest.skip("sim.py not implemented yet", allow_module_level=True)

SEEDS = [0, 1, 2]
NON_TARGETS = range(2, 12)


@pytest.fixture(scope="module", params=SEEDS)
def net(request):
    return sim.generate_network(np.random.default_rng(request.param))


@pytest.fixture(scope="module")
def states(net):
    return sim.fault_state(net), sim.target_state(net)


def test_constants():
    assert sim.SIGMA > 0 and sim.X_MAX > 0 and sim.DEAD_TIME > 0


def test_deterministic_per_seed():
    a = sim.generate_network(np.random.default_rng(7))
    b = sim.generate_network(np.random.default_rng(7))
    assert np.array_equal(a.W, b.W) and np.allclose(a.beta, b.beta)
    assert np.allclose(a.gamma, b.gamma)


def test_structure(net):
    W = np.asarray(net.W)
    assert W.shape == (12, 12) and net.n_nodes == 12
    assert set(np.unique(W)) <= {-1, 0, 1}
    assert not np.any(np.diag(W)), "no self-loops"
    assert W[0, 1] == -1 and W[1, 0] == -1, "g0 and g1 must repress each other"
    assert 15 <= np.count_nonzero(W) <= 20


def test_two_distinct_attractors(states):
    f, t = states
    assert f[0] > 2 * f[1], "fault state: g0 high, g1 low"
    assert t[1] > 2 * t[0], "target state: g1 high, g0 low"
    assert abs(f[0] - f[1]) > 6 * sim.SIGMA, "states must be far apart relative to noise"


def test_attractors_are_stable(net, states):
    rng = np.random.default_rng(0)
    for x in states:
        kicked = x * (1 + 0.1 * rng.standard_normal(x.shape)) + 0.01
        back = sim.steady_state(net, np.clip(kicked, 0, None))
        assert np.max(np.abs(back - x)) < 3 * sim.SIGMA


def test_measure_is_fault_state_plus_noise(net, states):
    rng = np.random.default_rng(1)
    reads = np.array([sim.measure(net, rng) for _ in range(30)])
    assert np.allclose(reads.mean(0), states[0], atol=2 * sim.SIGMA)
    sd = reads.std(0).mean()
    assert 0.5 * sim.SIGMA < sd < 2 * sim.SIGMA, f"noise sd {sd} vs SIGMA {sim.SIGMA}"


def test_no_state_carries_over(net, states):
    rng = np.random.default_rng(2)
    sim.measure(net, rng, clamps={0: 0.0})
    after = np.mean([sim.measure(net, rng) for _ in range(10)], axis=0)
    assert np.allclose(after, states[0], atol=2 * sim.SIGMA)


def test_some_perturbation_is_visible(net, states):
    f = states[0]
    moved = [
        np.max(np.abs(sim.steady_state(net, f, {j: lvl}) - f))
        for j in NON_TARGETS for lvl in (0.0, sim.X_MAX)
    ]
    assert max(moved) > 4 * sim.SIGMA


def test_saturated_edge_looks_absent_from_fault_state(net, states):
    i, j = net.saturated_edge
    assert net.W[i, j] != 0
    f = states[0]
    d_zero = abs(sim.steady_state(net, f, {j: 0.0})[i] - f[i])
    d_high = abs(sim.steady_state(net, f, {j: sim.X_MAX})[i] - f[i])
    assert min(d_zero, d_high) < 2 * sim.SIGMA, "one direction must look like no edge"
    assert max(d_zero, d_high) > 4 * sim.SIGMA, "the other must reveal it"


def test_clamping_g0_to_zero_flips_and_holds(net):
    out = sim.intervene(net, {0: 0.0})
    assert out["success"]
    rel = np.asarray(out["released_after"])
    assert rel[1] > 2 * rel[0], "after release the system stays in the target state"


def test_intervention_problem_is_nontrivial(net):
    """Some single upstream clamp must work (so a solution exists), but not most of them."""
    wins = [(j, lvl) for j in NON_TARGETS for lvl in (0.0, sim.X_MAX)
            if sim.intervene(net, {j: lvl})["success"]]
    assert 1 <= len(wins) <= 6, f"{len(wins)} of 20 single upstream clamps succeed: {wins}"


def test_intervene_reports_states(net, states):
    out = sim.intervene(net, {0: 0.0})
    for key in ("before", "after", "released_after"):
        assert np.asarray(out[key]).shape == (12,)
    assert np.allclose(out["before"], states[0], atol=1e-6 + 3 * sim.SIGMA)


def test_time_series_dead_time_and_shape(net, states):
    f = states[0]
    t, X = sim.time_series(net, np.random.default_rng(3), {0: 0.0}, duration=20.0)
    t, X = np.asarray(t), np.asarray(X)
    assert X.shape == (len(t), 12) and np.all(np.diff(t) > 0)
    assert t[-1] == pytest.approx(20.0, rel=0.1)
    early = X[t < sim.DEAD_TIME]
    assert len(early) > 0, "sample at least once inside the dead time"
    assert np.all(np.abs(early[:, 0] - f[0]) < 4 * sim.SIGMA), "clamp must not act before DEAD_TIME"
    assert X[-1, 0] < 4 * sim.SIGMA, "clamped node ends at its clamp level"


def test_steady_state_is_fast_enough(net, states):
    """plan.py will run thousands of these; keep one call well under 50 ms."""
    t0 = time.perf_counter()
    for j in NON_TARGETS:
        sim.steady_state(net, states[0], {j: 0.0})
    per_call = (time.perf_counter() - t0) / len(NON_TARGETS)
    assert per_call < 0.05, f"{per_call * 1000:.0f} ms per steady_state call"
