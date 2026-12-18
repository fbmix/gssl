import numpy as np
import pytest

from gssl import rFME
from _test_helpers import (
    assert_single_neighbor_embedding,
    fit_anchor_model,
    flae_reference,
    nearest_anchor_membership,
    rfme_anchor_reference,
)


def test_rfme_single_neighbor_flae_embedding(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    assert_single_neighbor_embedding(
        rFME, anchors, X, labels, {"s": 1, "beta": 0.8}
    )


def test_rfme_flae_multi_neighbor_weights_match_dense_reference(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(rFME, anchors, X)
    beta = 0.8

    model.predict(labels, s=2, beta=beta, return_soft=True)

    nearest, expected_weights = flae_reference(X, model.anchor, 2, beta)
    expected = np.zeros((len(X), len(anchors)))
    expected[np.arange(len(X))[:, None], nearest] = expected_weights
    np.testing.assert_allclose(
        model.Z.toarray(), expected, rtol=1e-9, atol=1e-11
    )


def test_rfme_scores_match_independent_anchor_system(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(rFME, anchors, X)
    parameters = dict(ul=5.0, uu=0.2, mu=0.7, gamma=1.3)

    _, actual_scores = model.predict(
        labels,
        K=2,
        s=1,
        beta=0.8,
        class_norm=False,
        return_soft=True,
        **parameters,
    )
    Z = nearest_anchor_membership(X, model.anchor)
    expected_scores = rfme_anchor_reference(
        model.anchor, Z, labels, **parameters
    )

    np.testing.assert_allclose(
        actual_scores, expected_scores, rtol=2e-7, atol=2e-9
    )


def test_rfme_class_normalization_is_columnwise(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    raw_model = fit_anchor_model(rFME, anchors, X)
    normalized_model = fit_anchor_model(rFME, anchors, X)
    options = {"s": 1, "beta": 0.8}

    _, raw_scores = raw_model.predict(
        labels, class_norm=False, return_soft=True, **options
    )
    _, normalized_scores = normalized_model.predict(
        labels, class_norm=True, return_soft=True, **options
    )
    expected = raw_scores / raw_scores.sum(axis=0, keepdims=True)

    np.testing.assert_allclose(normalized_scores, expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(normalized_scores.sum(axis=0), np.ones(2))


def test_rfme_inductive_projection_and_setup_guard(fixed_anchor_data):
    anchors, X, labels = fixed_anchor_data
    model = fit_anchor_model(rFME, anchors, X)

    with pytest.raises(AssertionError):
        model.predict_inductive(X[:2])

    model.predict(labels, s=1, use_testset=True)
    X_test = np.array([[1.25, 1.4], [2.8, 1.3], [1.3, 2.9]])
    predictions, scores = model.predict_inductive(X_test, return_soft=True)
    expected_scores = X_test @ model.projection + model.bias[None]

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


def test_rfme_rejects_flae_with_single_anchor():
    X = np.array([[0.5, 0.5]], dtype=np.float64)
    model = rFME(C=1, init_means=X.copy())
    model.fit(X, rng=3)

    with pytest.raises(ValueError, match="anchor must contain at least two rows"):
        model.predict(np.array([0]), s=1, beta=0.8, return_soft=True)
