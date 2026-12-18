"""Display-only scoring against ground truth."""

import numpy as np

from gene_agent.truth import decision_nodes, f1_decision, f1_global, most_likely


def _chain():
    # 3 -> 2 -> 0 (activations), 0 -| 1, 1 -| 0, 0 -> 4 (downstream, off the decision paths)
    W = np.zeros((5, 5), dtype=int)
    W[2, 3] = 1
    W[0, 2] = 1
    W[1, 0] = W[0, 1] = -1
    W[4, 0] = 1
    return W


def test_perfect_and_empty():
    W = _chain()
    assert f1_global(W, W) == 1.0 and f1_decision(W, W) == 1.0
    assert f1_global(np.zeros_like(W), W) == 0.0


def test_wrong_sign_is_fp_and_fn():
    W = _chain()
    est = W.copy()
    est[2, 3] = -1
    # 5 true edges, 4 right: tp=4, fp=1, fn=1
    assert np.isclose(f1_global(est, W), 8 / 10)


def test_decision_nodes_follow_paths_into_targets():
    assert decision_nodes(_chain(), (0, 1)) == {0, 1, 2, 3}


def test_decision_f1_ignores_downstream_edges():
    W = _chain()
    est = W.copy()
    est[4, 0] = 0          # miss the downstream edge
    est[4, 3] = 1          # and invent another downstream one
    assert f1_decision(est, W) == 1.0 and f1_global(est, W) < 1.0


def test_most_likely_from_array_and_rows():
    n = 3
    P = np.tile([0.1, 0.1, 0.8], (n, n, 1))
    P[0, 1] = [0.1, 0.7, 0.2]
    P[2, 0] = [0.6, 0.2, 0.2]
    W = most_likely(P, n)
    assert W[0, 1] == -1 and W[2, 0] == 1 and np.count_nonzero(W) == 2
    rows = [[i, j, *P[i, j]] for i in range(n) for j in range(n) if i != j]
    assert np.array_equal(most_likely(rows, n), W)
