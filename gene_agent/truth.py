"""Ground-truth scoring: f1_global and f1_decision. Display only; never exposed to the agent.

W[i, j] = effect of j on i, in {-1, 0, +1}. Scores are signed and over ordered pairs i != j:
an edge with the wrong sign counts as both a false positive and a false negative.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

SIGNS = np.array([1, -1, 0])  # posterior channel order: p_act, p_rep, p_none


def most_likely(posterior_rows, n: int) -> np.ndarray:
    """Argmax signed network from an (n, n, 3) posterior or rows [i, j, p_act, p_rep, p_none]."""
    P = np.asarray(posterior_rows, float)
    if P.shape == (n, n, 3):
        W = SIGNS[P.argmax(-1)]
    else:
        W = np.zeros((n, n), dtype=int)
        for i, j, *p in P.reshape(-1, 5):
            W[int(i), int(j)] = SIGNS[int(np.argmax(p))]
    W = W.astype(int)
    np.fill_diagonal(W, 0)
    return W


def _f1(W_est: np.ndarray, W_true: np.ndarray, mask: np.ndarray) -> float:
    est, true = np.asarray(W_est)[mask], np.asarray(W_true)[mask]
    tp = np.sum((est != 0) & (est == true))
    fp = np.sum((est != 0) & (est != true))
    fn = np.sum((true != 0) & (est != true))
    denom = 2 * tp + fp + fn
    return 1.0 if denom == 0 else float(2 * tp / denom)


def f1_global(W_est, W_true) -> float:
    n = np.asarray(W_true).shape[0]
    return _f1(W_est, W_true, ~np.eye(n, dtype=bool))


def decision_nodes(W_true, targets: Iterable[int]) -> set[int]:
    """Target nodes plus every node with a directed path into one of them in the true graph."""
    W = np.asarray(W_true)
    found = set(int(t) for t in targets)
    frontier = list(found)
    while frontier:
        i = frontier.pop()
        for j in np.nonzero(W[i])[0]:  # j regulates i
            if int(j) not in found:
                found.add(int(j))
                frontier.append(int(j))
    return found


def f1_decision(W_est, W_true, targets: Iterable[int] = (0, 1)) -> float:
    """f1 over pairs (i, j) whose regulated node i is a decision node."""
    n = np.asarray(W_true).shape[0]
    rows = np.zeros(n, dtype=bool)
    rows[list(decision_nodes(W_true, targets))] = True
    return _f1(W_est, W_true, rows[:, None] & ~np.eye(n, dtype=bool))
