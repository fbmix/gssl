import numpy as np
import pytest

from gssl import fFME
from _test_helpers import (
    assert_single_neighbor_embedding,
    ffme_primal_reference,
    fit_anchor_model,
    nearest_anchor_membership,
)


def test_ffme_single_neighbor_lae_embedding(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    assert_single_neighbor_embedding(
        fFME, anchors, X, labels, {"s": 1, "flag": 1, "cn": 4}
    )


def test_ffme_gaussian_embedding_has_nearest_support_and_normalized_rows(
    fixed_anchor_data,
):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(fFME, anchors, X)

    model.predict(labels, s=2, flag=0, return_soft=True)

    distances = np.sum(
        (X[:, None, :] - model.anchor[None, :, :]) ** 2, axis=2
    )
    expected_neighbors = np.argsort(distances, axis=1)[:, :2]
    actual = model.Z.toarray()
    for row, neighbors in enumerate(expected_neighbors):
        assert np.count_nonzero(actual[row]) == 2
        assert set(np.flatnonzero(actual[row])) == set(neighbors)
    assert np.isfinite(actual).all()
    assert np.all(actual >= 0)
    np.testing.assert_allclose(actual.sum(axis=1), np.ones(len(X)))


def test_ffme_scores_match_independent_primal_system(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(fFME, anchors, X)
    parameters = dict(ul=5.0, uu=0.2, mu=0.7, gamma=1.3)

    _, actual_scores = model.predict(
        labels,
        K=2,
        s=1,
        flag=1,
        cn=4,
        class_norm=False,
        return_soft=True,
        **parameters,
    )
    Z = nearest_anchor_membership(X, anchors)
    expected_scores = ffme_primal_reference(X, Z, labels, **parameters)

    np.testing.assert_allclose(
        actual_scores, expected_scores, rtol=2e-7, atol=2e-9
    )


def test_ffme_class_normalization_is_columnwise(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    raw_model = fit_anchor_model(fFME, anchors, X)
    normalized_model = fit_anchor_model(fFME, anchors, X)
    options = {"s": 1, "flag": 1, "cn": 4}

    _, raw_scores = raw_model.predict(
        labels, class_norm=False, return_soft=True, **options
    )
    _, normalized_scores = normalized_model.predict(
        labels, class_norm=True, return_soft=True, **options
    )
    expected = raw_scores / raw_scores.sum(axis=0, keepdims=True)

    np.testing.assert_allclose(normalized_scores, expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(normalized_scores.sum(axis=0), np.ones(2))


def test_ffme_inductive_projection_and_setup_guard(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(fFME, anchors, X)

    with pytest.raises(AssertionError):
        model.predict_inductive(X[:2])

    model.predict(labels, s=1, use_testset=True)
    X_test = np.array([[1.25, 1.4], [2.8, 1.3], [1.3, 2.9]])
    predictions, scores = model.predict_inductive(X_test, return_soft=True)
    expected_scores = X_test @ model.W + model.b[None]

    np.testing.assert_allclose(scores, expected_scores)
    np.testing.assert_array_equal(predictions, expected_scores.argmax(axis=1))
    assert predictions.shape == (len(X_test),)
    assert scores.shape == (len(X_test), 2)
    np.testing.assert_allclose(
        np.vstack(
            (
                model.predict_inductive(X_test[:1], return_soft=True)[1],
                model.predict_inductive(X_test[1:], return_soft=True)[1],
            )
        ),
        scores,
    )


def test_ffme_gaussian_embedding_handles_zero_distance_scale():
    X = np.zeros((2, 2), dtype=np.float64)
    model = fFME(C=1, init_means=np.zeros((1, 2)))
    model.fit(X, rng=3)

    model._compute_Z(s=1, flag=0, cn=1)
    Z = model.Z

    assert np.isfinite(Z.data).all()
    np.testing.assert_array_equal(Z.toarray(), np.ones((2, 1)))
