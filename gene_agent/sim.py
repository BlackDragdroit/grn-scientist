"""Network generation, ODE integration, perturbations. Owns the noise sigma (single source).

dx_i/dt = beta_i * f_i(x) - gamma_i * x_i, with f_i the product of Hill terms over the
regulators of i (activator: x^n/(K^n+x^n), repressor: K^n/(K^n+x^n)). Forward Euler.
W[i, j] is the effect of node j on node i, in {-1, 0, +1}.

clamps: dict[int, float] mapping node index -> held level (0.0 = clamp_zero, X_MAX = clamp_high).
Every experiment starts from a fresh copy of the fault attractor; nothing carries over.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

N_NODES = 12
X_MAX = 4.0             # clamp_high level; natural levels sit in roughly [0, 3.5]
SIGMA = 0.2             # measurement noise sd, ~5% of the dynamic range. Import, never redefine.
DEAD_TIME = 1.0         # time before a perturbation takes effect in a time series
DT = 0.02               # Euler step (gamma * DT << 1 keeps x >= 0)
BATCH_DT = 0.04         # batched Euler: ~2x fewer steps, still matches steady_state within 1e-3
TOL = 1e-4              # steady state when max|dx/dt| < TOL
CHECK_EVERY = 25        # Euler steps between convergence checks
MAX_STEPS = 10_000      # step cap per steady_state call (t = 200)
TARGETS = (0, 1)        # g0 high = fault, g1 high = target


@dataclass
class Network:
    n_nodes: int
    W: np.ndarray        # (n, n) int, W[i, j] = effect of j on i
    beta: np.ndarray     # (n,) max production rate
    gamma: np.ndarray    # (n,) removal rate
    K: np.ndarray        # (n, n) Hill threshold per edge
    n_hill: np.ndarray   # (n, n) Hill exponent per edge
    saturated_edge: tuple[int, int] | None = None
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def terms(self) -> tuple[np.ndarray, ...]:
        """Precomputed arrays for the right-hand side: act, rep, K^n, n."""
        if "terms" not in self._cache:
            W = np.asarray(self.W)
            nh = np.where(W != 0, self.n_hill, 1.0)
            Kn = np.where(W != 0, np.asarray(self.K, float) ** nh, 1.0)
            self._cache["terms"] = ((W == 1).astype(float), (W == -1).astype(float), Kn, nh)
        return self._cache["terms"]

    def edges(self) -> tuple[np.ndarray, ...]:
        """Stacked edge arrays (i, j, sign, K, n_hill) for the sparse batched rhs."""
        if "edges" not in self._cache:
            W = np.asarray(self.W)
            ii, jj = np.nonzero(W)
            self._cache["edges"] = (
                ii.astype(int), jj.astype(int), W[ii, jj].astype(int),
                np.asarray(self.K, float)[ii, jj], np.asarray(self.n_hill, float)[ii, jj],
            )
        return self._cache["edges"]


# --- dynamics ----------------------------------------------------------------------------

def _rhs(x: np.ndarray, act, rep, Kn, nh, beta, gamma) -> np.ndarray:
    """dx/dt for x of shape (..., n). Column j of the (n, n) term matrix is the source."""
    xn = x[..., None, :] ** nh
    h = xn / (Kn + xn)
    f = (1.0 + act * (h - 1.0) - rep * h).prod(-1)
    return beta * f - gamma * x


def _clamp_arrays(n: int, clamps: dict[int, float] | None) -> tuple[np.ndarray, np.ndarray]:
    free = np.ones(n)
    level = np.zeros(n)
    for i, v in (clamps or {}).items():
        free[int(i)] = 0.0
        level[int(i)] = float(v)
    return free, level


def steady_state(net: Network, x0, clamps: dict[int, float] | None = None) -> np.ndarray:
    """Noise-free: integrate from x0 with clamped nodes held until max|dx/dt| < TOL."""
    act, rep, Kn, nh = net.terms()
    free, level = _clamp_arrays(net.n_nodes, clamps)
    x = np.asarray(x0, float) * free + level
    step = DT * free
    for _ in range(MAX_STEPS // CHECK_EVERY):
        for _ in range(CHECK_EVERY):
            dx = _rhs(x, act, rep, Kn, nh, net.beta, net.gamma)
            x = x + step * dx
        if np.max(np.abs(dx * free)) < TOL:
            break
    return x


def _rhs_edges(x: np.ndarray, edges, beta, gamma) -> np.ndarray:
    """dx/dt for x of shape (C, n). Hill terms are vectorised over edges; products stay sparse."""
    ii, jj, sign, K, nh = edges
    xj = np.maximum(x[:, jj], 0.0)
    h = xj ** nh / (K ** nh + xj ** nh)
    term = np.where(sign > 0, h, 1.0 - h)
    prod = np.ones_like(x)
    for e in range(ii.shape[0]):
        prod[:, ii[e]] *= term[:, e]
    return beta * prod - gamma * x


def steady_state_batch(net: Network, X0, clamps_list: list[dict[int, float] | None]) -> np.ndarray:
    """steady_state for many initial conditions / clamp sets of one network at once.

    X0: (C, n). Returns (C, n). Each row stops independently at max|dx/dt| < TOL.
    """
    edges = net.edges()
    X0 = np.asarray(X0, float)
    C, n = X0.shape
    free = np.ones((C, n))
    level = np.zeros((C, n))
    for c, clamps in enumerate(clamps_list):
        for i, v in (clamps or {}).items():
            free[c, int(i)] = 0.0
            level[c, int(i)] = float(v)
    x = X0 * free + level
    step = BATCH_DT * free
    active = np.arange(C)
    max_checks = int(MAX_STEPS * DT / BATCH_DT) // CHECK_EVERY
    for _ in range(max_checks):
        if active.size == 0:
            break
        xa, stepa, freea = x[active], step[active], free[active]
        dx_a = np.zeros_like(xa)
        for _ in range(CHECK_EVERY):
            dx_a = _rhs_edges(xa, edges, net.beta, net.gamma)
            xa = np.maximum(xa + stepa * dx_a, 0.0)
        x[active] = xa
        active = active[np.max(np.abs(dx_a * freea), axis=1) >= TOL]
    return x


def fault_state(net: Network) -> np.ndarray:
    """The attractor with g0 high and g1 low (noise-free). Every experiment starts here."""
    if "fault" not in net._cache:
        x0 = net.beta / net.gamma
        x0[1] = 0.0
        net._cache["fault"] = steady_state(net, x0)
    return net._cache["fault"].copy()


def target_state(net: Network) -> np.ndarray:
    """The attractor with g1 high and g0 low (noise-free)."""
    if "target" not in net._cache:
        x0 = net.beta / net.gamma
        x0[0] = 0.0
        net._cache["target"] = steady_state(net, x0)
    return net._cache["target"].copy()


def in_target(x) -> bool:
    x = np.asarray(x)
    return bool(x[1] > 2 * x[0] and x[1] - x[0] > 6 * SIGMA)


# --- experiments ---------------------------------------------------------------------------

def measure(net: Network, rng: np.random.Generator,
            clamps: dict[int, float] | None = None) -> np.ndarray:
    """Fresh from the fault state, apply clamps, settle, read every node with Gaussian noise."""
    x = steady_state(net, fault_state(net), clamps)
    return x + rng.normal(0.0, SIGMA, net.n_nodes)


def time_series(net: Network, rng: np.random.Generator, clamps: dict[int, float] | None,
                duration: float, sample_dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Noisy trajectory from the fault state. Clamps take effect only at t = DEAD_TIME.

    Sampled every `sample_dt`, fine enough to resolve the direct-vs-indirect lag (~ln2/gamma).
    Returns (t, X) with t of shape (n_samples,) and X of shape (n_samples, n_nodes).
    """
    act, rep, Kn, nh = net.terms()
    free, level = _clamp_arrays(net.n_nodes, clamps)
    n_steps = max(round(duration / DT), 1)
    every = max(round(sample_dt / DT), 1)
    sample_at = set(range(0, n_steps + 1, every)) | {n_steps}
    dead_step = round(DEAD_TIME / DT)

    x = fault_state(net)
    ones = np.ones(net.n_nodes)
    ts, xs = [], []
    for k in range(n_steps + 1):
        if k == dead_step:
            x = x * free + level
        if k in sample_at:
            ts.append(k * DT)
            xs.append(x.copy())
        dx = _rhs(x, act, rep, Kn, nh, net.beta, net.gamma)
        x = x + DT * (free if k >= dead_step else ones) * dx
    X = np.array(xs) + rng.normal(0.0, SIGMA, (len(xs), net.n_nodes))
    return np.array(ts), X


def intervene(net: Network, clamps: dict[int, float]) -> dict[str, Any]:
    """Noise-free: from the fault state apply clamps, settle, release them, settle again."""
    before = fault_state(net)
    after = steady_state(net, before, clamps)
    released = steady_state(net, after)
    return {
        "before": before.tolist(),
        "after": after.tolist(),
        "released_after": released.tolist(),
        "success": in_target(released),
    }


def nominal_network(W) -> Network:
    """A signed structure with the agent's default parameters (issue #4).

    Used by infer.py and plan.py so sampled-network predictions agree. Hidden networks
    have per-edge K, n_hill and per-node beta/gamma; this mismatch is intentional.
    """
    W = np.asarray(W, dtype=int)
    n = W.shape[0]
    beta = np.full(n, 3.0)
    beta[list(TARGETS)] = 3.5
    return Network(n, W.copy(), beta, np.ones(n), np.ones((n, n)), np.full((n, n), 2.0))


# --- generation ----------------------------------------------------------------------------

def generate_network(rng: np.random.Generator, n_nodes: int = N_NODES,
                     max_tries: int = 2000) -> Network:
    """Toggle switch on g0/g1 plus random periphery, regenerated until every check passes."""
    for _ in range(max_tries):
        net = _random_network(rng, n_nodes)
        if net is not None and _passes_checks(net, rng):
            return net
    raise RuntimeError(f"no valid network after {max_tries} tries")


def _random_network(rng: np.random.Generator, n: int) -> Network | None:
    W = np.zeros((n, n), dtype=int)
    W[0, 1] = W[1, 0] = -1
    others = np.arange(2, n)
    n_edges = int(rng.integers(15, 21))
    n_in = int(rng.integers(2, 4))    # non-target -> switch
    n_out = int(rng.integers(3, 6))   # switch -> non-target

    def try_add(i: int, j: int) -> bool:
        if i == j or W[i, j] != 0 or W[j, i] != 0 or np.count_nonzero(W[i]) >= 3:
            return False
        W[i, j] = 1 if rng.random() < 0.6 else -1
        return True

    def fill(count: int, pick) -> None:
        added = 0
        for _ in range(200):
            if added == count:
                return
            added += try_add(*pick())

    fill(n_in, lambda: (int(rng.integers(0, 2)), int(rng.choice(others))))
    fill(n_out, lambda: (int(rng.choice(others)), int(rng.integers(0, 2))))
    for k in others:  # every peripheral node touches at least one edge
        if not W[k].any() and not W[:, k].any():
            o = int(rng.choice(others[others != k]))
            try_add(*((k, o) if rng.random() < 0.5 else (o, k)))
    fill(n_edges - np.count_nonzero(W), lambda: tuple(int(v) for v in rng.choice(others, 2)))
    if not 15 <= np.count_nonzero(W) <= 20:
        return None

    gamma = rng.uniform(0.5, 1.5, n)
    level = rng.uniform(2.0, 3.0, n)
    level[[0, 1]] = 3.5
    K = np.ones((n, n))
    n_hill = np.ones((n, n))
    edges = W != 0
    K[edges] = rng.uniform(0.6, 1.4, edges.sum())
    n_hill[edges] = rng.uniform(1.5, 3.0, edges.sum())
    K[0, 1] = K[1, 0] = 1.0
    n_hill[0, 1] = n_hill[1, 0] = 2.0
    net = Network(n, W, gamma * level, gamma, K, n_hill)

    # One edge deep in saturation: its source sits far above K in the fault state, so
    # clamp_high changes nothing downstream and only clamp_zero reveals the edge.
    f = fault_state(net)
    cands = [(int(i), int(j)) for i, j in zip(*np.nonzero(W)) if j >= 2 and f[j] > 1.5]
    if not cands:
        return None
    i, j = cands[int(rng.integers(len(cands)))]
    K = K.copy()
    K[i, j] = f[j] * rng.uniform(0.08, 0.15)
    return Network(n, W, gamma * level, gamma, K, n_hill, saturated_edge=(i, j))


def _passes_checks(net: Network, rng: np.random.Generator) -> bool:
    """The contract's properties, with margin. Cheap checks first."""
    f, t = fault_state(net), target_state(net)
    if not (f[0] > 3 * f[1] and t[1] > 3 * t[0]):
        return False
    if f[0] - f[1] < 8 * SIGMA or t[1] - t[0] < 8 * SIGMA:
        return False

    i, j = net.saturated_edge
    d_zero = abs(steady_state(net, f, {j: 0.0})[i] - f[i])
    d_high = abs(steady_state(net, f, {j: X_MAX})[i] - f[i])
    if min(d_zero, d_high) > SIGMA or max(d_zero, d_high) < 5 * SIGMA:
        return False

    if not intervene(net, {0: 0.0})["success"]:
        return False

    for x in (f, t):
        for _ in range(3):
            kicked = np.clip(x * (1 + 0.15 * rng.standard_normal(x.shape)) + 0.02, 0, None)
            if np.max(np.abs(steady_state(net, kicked) - x)) > 1.5 * SIGMA:
                return False

    wins, moved = 0, 0.0
    for k in range(2, net.n_nodes):
        for lvl in (0.0, X_MAX):
            out = intervene(net, {k: lvl})
            wins += out["success"]
            moved = max(moved, float(np.max(np.abs(np.asarray(out["after"]) - f))))
            if wins > 6:
                return False
    return 1 <= wins <= 6 and moved > 5 * SIGMA
