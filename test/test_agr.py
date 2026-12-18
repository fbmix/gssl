import numpy as np
import pytest
from scipy import sparse

from gssl import AGR
from gssl.utils.anchor_embedding import anchor_graph
from _test_helpers import assert_single_neighbor_embedding, fit_anchor_model


@pytest.fixture
def agr_case():
    anchors = np.array(
        [
            [1.0, 1.0],
            [3.0, 1.0],
            [1.0, 3.0],
            [3.0, 3.0],
        ]
    )
    X = np.vstack(
        [
            anchors + np.array([[0.2, 0.1], [0.2, -0.1], [-0.2, 0.1], [-0.2, -0.1]]),
            anchors
            + np.array([[0.3, 0.15], [0.3, -0.15], [-0.3, 0.15], [-0.3, -0.15]]),
        ]
    )
    label_train = np.array([0, -1, 0, 1, -1, -1, 1, -1], dtype=np.int64)
    return anchors, X, label_train


def _fitted_agr(anchors, X):
    model = AGR(C=len(anchors), init_means=anchors.copy())
    model.fit(X, rng=7)
    return model


def _reference_flag_zero(X, anchors, label_train, gamma, K):
    """Dense formulation of AGR with one nearest anchor and Gaussian weights."""
    distances = np.sum((X[:, None, :] - anchors[None, :, :]) ** 2, axis=2)
    nearest = np.argmin(distances, axis=1)
    Z = np.eye(len(anchors), dtype=np.float64)[nearest]

    labeled_indices = np.flatnonzero(label_train != -1)
    Y = np.eye(K, dtype=np.float64)[label_train[labeled_indices]]
    Z_labeled = Z[labeled_indices]

    W = Z.T @ Z
    inverse_anchor_mass = np.diag(1.0 / Z.sum(axis=0))
    laplacian = W - W @ inverse_anchor_mass @ W
    system = Z_labeled.T @ Z_labeled + gamma * laplacian
    system += 1e-6 * np.eye(len(anchors))
    class_matrix = np.linalg.solve(system, Z_labeled.T @ Y)

    soft_labels = Z @ class_matrix
    soft_labels /= soft_labels.sum(axis=0, keepdims=True)
    predictions = np.argmax(soft_labels, axis=1)
    predictions[label_train != -1] = label_train[label_train != -1]
    return predictions, soft_labels


def test_predict_matches_independent_dense_reference(agr_case):
    anchors, X, label_train = agr_case
    model = _fitted_agr(anchors, X)
    gamma = 0.7

    actual_labels, actual_soft = model.predict(
        label_train,
        s=1,
        flag=0,
        gamma=gamma,
        return_soft=True,
    )
    expected_labels, expected_soft = _reference_flag_zero(
        X, model.anchor, label_train, gamma=gamma, K=2
    )

    np.testing.assert_array_equal(actual_labels, expected_labels)
    np.testing.assert_allclose(actual_soft, expected_soft, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(actual_soft.sum(axis=0), np.ones(2))


def test_lae_anchor_graph_has_one_unit_weight_per_sample(agr_case):
    anchors, X, label_train = agr_case
    model = _fitted_agr(anchors, X)

    model.predict(label_train, s=1, flag=1, return_soft=True)

    assert sparse.isspmatrix_csr(model.Z)
    assert model.Z.shape == (len(X), len(anchors))
    np.testing.assert_allclose(np.asarray(model.Z.sum(axis=1)).ravel(), 1.0)


def test_agr_single_neighbor_embedding(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    assert_single_neighbor_embedding(
        AGR, anchors, X, labels, {"s": 1, "flag": 1, "cn": 4}
    )


def test_single_anchor_and_all_labeled_boundary():
    X = np.array([[0.1, 0.2], [1.1, 0.2], [0.1, 1.2]])
    labels = np.array([0, 1, 1], dtype=np.int64)
    model = AGR(C=1, init_means=np.array([[1 / 3, 1 / 3]]))
    model.fit(X, rng=3)

    predictions, soft = model.predict(labels, s=1, flag=1, return_soft=True)

    assert predictions.shape == labels.shape
    assert soft.shape == (len(X), 2)
    assert np.isfinite(soft).all()
    np.testing.assert_array_equal(predictions, labels)


def test_predict_rejects_more_neighbors_than_anchors(agr_case):
    anchors, X, label_train = agr_case
    model = _fitted_agr(anchors, X)

    with pytest.raises(RuntimeError, match="k out of range"):
        model.predict(label_train, s=len(anchors) + 1, flag=0)


def test_fit_rejects_zero_components(agr_case):
    anchors, _, _ = agr_case
    model = AGR(C=0)

    with pytest.raises(ValueError):
        model.fit(anchors, rng=7)


def test_gaussian_anchor_graph_handles_zero_distance_scale():
    X = np.zeros((2, 2), dtype=np.float64)
    anchors = np.zeros((1, 2), dtype=np.float64)

    Z = anchor_graph(X, anchors, s=1, flag=0)

    np.testing.assert_array_equal(Z.toarray(), np.ones((2, 1)))


def test_anchor_graph_rejects_mismatched_feature_dimensions():
    X = np.ones((2, 3), dtype=np.float64)
    anchors = np.ones((1, 2), dtype=np.float64)

    with pytest.raises(ValueError):
        anchor_graph(X, anchors, s=1, flag=0)
