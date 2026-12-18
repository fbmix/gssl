import numpy as np
import pytest

from gssl import EAGR
from _test_helpers import (
    assert_single_neighbor_embedding,
    fit_anchor_model,
    flae_reference,
    nearest_anchor_membership,
)


def _normalized_laplacian_reference(Z):
    W = Z.T @ Z
    degree = W.sum(axis=1)
    inverse_sqrt_degree = np.divide(
        1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0
    )
    D = np.diag(inverse_sqrt_degree)
    return np.eye(W.shape[0]) - D @ W @ D


def test_eagr_scores_match_independent_dense_reference(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(EAGR, anchors, X)
    gamma = 0.65

    actual_labels, actual_scores = model.predict(
        labels, s=1, beta=0.8, gamma=gamma, return_soft=True
    )
    Z = nearest_anchor_membership(X, model.anchor)
    known = np.flatnonzero(labels != -1)
    Z_labeled = Z[known]
    Y = np.eye(2)[labels[known]]
    system = Z_labeled.T @ Z_labeled + gamma * _normalized_laplacian_reference(Z)
    system += 1e-6 * np.eye(len(anchors))
    expected_scores = Z @ np.linalg.solve(system, Z_labeled.T @ Y)
    expected_scores /= expected_scores.sum(axis=0, keepdims=True)
    expected_labels = expected_scores.argmax(axis=1)
    expected_labels[labels != -1] = labels[labels != -1]

    np.testing.assert_array_equal(actual_labels, expected_labels)
    np.testing.assert_allclose(actual_scores, expected_scores, rtol=1e-9, atol=1e-11)


def test_eagr_single_neighbor_embedding(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    assert_single_neighbor_embedding(
        EAGR, anchors, X, labels, {"s": 1, "beta": 0.8}
    )


def test_eagr_flae_multi_neighbor_weights_match_dense_reference(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(EAGR, anchors, X)
    beta = 0.8

    model.predict(labels, s=2, beta=beta, return_soft=True)

    nearest, expected_weights = flae_reference(X, model.anchor, 2, beta)
    expected = np.zeros((len(X), len(anchors)))
    expected[np.arange(len(X))[:, None], nearest] = expected_weights
    np.testing.assert_allclose(
        model.Z.toarray(), expected, rtol=1e-9, atol=1e-11
    )


def test_eagr_rejects_neighbor_count_above_anchor_count(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(EAGR, anchors, X)

    with pytest.raises(RuntimeError, match="k out of range"):
        model.predict(labels, s=len(anchors) + 1)


def test_eagr_rejects_flae_with_single_anchor():
    X = np.array([[0.5, 0.5]], dtype=np.float64)
    model = EAGR(C=1, init_means=X.copy())
    model.fit(X, rng=3)

    with pytest.raises(ValueError, match="anchor must contain at least two rows"):
        model.predict(np.array([0]), s=1, beta=0.8, return_soft=True)
