"""Noise-free true trajectories for the cell animation. Display only; the agent never sees this.

`frames` replays an intervention on the real network with the same forward Euler as
`sim.steady_state`, then subsamples the path. No rng, no noise.
"""

from __future__ import annotations

import numpy as np

from gene_agent import sim

N_BEFORE = 8
MIN_CLAMP_TIME = 10.0
N_CLAMP = 32
N_RELEASE = 32


def _production(x: np.ndarray, terms, beta: np.ndarray) -> np.ndarray:
    """beta_i * f_i(x): the same regulatory product as sim._rhs, before gamma*x."""
    act, rep, Kn, nh = terms
    xn = x[..., None, :] ** nh
    h = xn / (Kn + xn)
    f = (1.0 + act * (h - 1.0) - rep * h).prod(-1)
    return np.maximum(beta * f, 0.0)


def _normalize_clamps(clamps) -> dict[int, float]:
    return {int(i): float(v) for i, v in (clamps or {}).items()}


def _as_row(v: np.ndarray) -> list[float]:
    return [float(x) for x in v]


def _integrate(net, x0, clamps, min_time: float) -> tuple[list[float], list[np.ndarray]]:
    """Forward Euler until settled (same check as sim.steady_state) and t >= min_time."""
    act, rep, Kn, nh = net.terms()
    free, level = sim._clamp_arrays(net.n_nodes, clamps)
    x = np.asarray(x0, float).copy() * free + level
    step = sim.DT * free
    ts = [0.0]
    xs = [x.copy()]
    elapsed = 0.0
    dx = np.zeros(net.n_nodes)
    for _ in range(sim.MAX_STEPS // sim.CHECK_EVERY):
        for _ in range(sim.CHECK_EVERY):
            dx = sim._rhs(x, act, rep, Kn, nh, net.beta, net.gamma)
            x = x + step * dx
            elapsed += sim.DT
            ts.append(elapsed)
            xs.append(x.copy())
        if np.max(np.abs(dx * free)) < sim.TOL and elapsed + 1e-12 >= min_time:
            break
    return ts, xs


def _even_indices(n: int, k: int) -> list[int]:
    if n <= 0:
        return []
    if n == 1 or k <= 1:
        return [0] if n else []
    k = min(max(k, 2), n)
    raw = [round(i * (n - 1) / (k - 1)) for i in range(k)]
    idx: list[int] = []
    for i in raw:
        if not idx or i != idx[-1]:
            idx.append(i)
    if idx[-1] != n - 1:
        idx[-1] = n - 1
    return idx


def frames(net, clamps) -> dict:
    clamps = _normalize_clamps(clamps)
    terms = net.terms()
    x0 = sim.fault_state(net)

    t_out: list[float] = []
    x_out: list[list[float]] = []
    p_out: list[list[float]] = []
    ph_out: list[str] = []

    def emit(t: float, x: np.ndarray, phase: str) -> None:
        t_out.append(float(t))
        x_out.append(_as_row(x))
        p_out.append(_as_row(_production(x, terms, net.beta)))
        ph_out.append(phase)

    # Short stretch sitting in the fault state.
    t = 0.0
    for i in range(N_BEFORE):
        emit(t, x0, "before")
        if i + 1 < N_BEFORE:
            t += sim.DT

    # Apply clamps immediately, integrate, keep the clamp on for at least MIN_CLAMP_TIME.
    t_rel, x_cl = _integrate(net, x0, clamps, MIN_CLAMP_TIME)
    keep_c = _even_indices(len(x_cl), N_CLAMP)
    t_base = t
    for i in keep_c:
        emit(t_base + sim.DT + t_rel[i], x_cl[i], "clamped")
    t_after_clamp = t_out[-1]

    # Release: remove clamps, integrate until settled. Last frame is the settled state.
    t_free, x_free = _integrate(net, x_cl[-1], None, 0.0)
    keep_r = _even_indices(len(x_free), N_RELEASE)
    for i in keep_r:
        emit(t_after_clamp + sim.DT + t_free[i], x_free[i], "released")

    final = np.asarray(x_out[-1], float)
    return {
        "t": t_out,
        "x": x_out,
        "production": p_out,
        "phase": ph_out,
        "success": bool(sim.in_target(final)),
    }
