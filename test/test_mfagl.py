import numpy as np
import pytest

from gssl import MFAGL
from gssl.algorithms.mfaglwrapper import MFAGL as MFAGLWrapper
from _test_helpers import (
    assert_sparse_wrapper_prediction,
    dense_mixture_reference,
)


def test_mfagl_dense_scores_match_numpy_solve(dense_mixture_data):
    X, labels = dense_mixture_data
    model = MFAGL(C=3, D=3, H=2)
    model.fit(X, eps=1e-3, limit=10, rng=45, verbose=False)
    gamma = 0.8

    predictions, scores = model.predict(
        labels, gamma=gamma, class_norm=True, return_soft=True
    )
    expected_scores = dense_mixture_reference(
        model, labels, gamma, class_norm=True
    )
    expected_labels = expected_scores.argmax(axis=1)
    expected_labels[labels != -1] = labels[labels != -1]

    np.testing.assert_allclose(scores, expected_scores, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(predictions, expected_labels)
    assert np.isfinite(scores).all()


@pytest.mark.parametrize(
    ("threshold", "embedding_kind"),
    [("1/C", "threshold"), (2, "topk")],
    ids=["threshold", "topk"],
)
def test_mfagl_sparse_wrapper_embedding(threshold, embedding_kind, wrapper_data):
    X, labels = wrapper_data
    assert_sparse_wrapper_prediction(
        MFAGLWrapper,
        {"H": 2},
        X,
        labels,
        threshold=threshold,
        embedding_kind=embedding_kind,
        class_norm=True,
        class_norm_supported=True,
    )


def test_mfagl_missing_class_scores_remain_finite(dense_mixture_data):
    X, _ = dense_mixture_data
    model = MFAGL(C=3, D=3, H=2)
    model.fit(X, eps=1e-3, limit=8, rng=47, verbose=False)
    labels = np.full(len(X), -1, dtype=np.int64)
    labels[[0, 1]] = 0

    with pytest.warns(
        UserWarning,
        match="Inferred number of classes",
    ):
        _, scores = model.predict(labels, K=2, return_soft=True)

    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(scores[:, 1], np.zeros(len(X)))


def test_mfagl_rejects_zero_temperature(dense_mixture_data):
    X, labels = dense_mixture_data
    model = MFAGL(C=3, D=3, H=2)
    model.fit(X, eps=1e-3, limit=8, rng=48, verbose=False)

    with pytest.raises(ValueError):
        model.predict(labels, T=0.0)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf], ids=["nan", "inf"])
def test_mfagl_rejects_nonfinite_training_data(dense_mixture_data, bad_value):
    X, _ = dense_mixture_data
    X = X.copy()
    X[0, 0] = bad_value
    model = MFAGL(C=3, D=3, H=2)

    with pytest.raises(ValueError):
        model.fit(X, eps=1e-3, limit=4, rng=50, verbose=False)
