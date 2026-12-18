import numpy as np
import pytest

from gssl import DDGL
from gssl.algorithms.ddglwrapper import DDGL as DDGLWrapper
from _test_helpers import (
    assert_sparse_wrapper_prediction,
    dense_mixture_reference,
)


def test_ddgl_dense_scores_match_numpy_solve(dense_mixture_data):
    X, labels = dense_mixture_data
    model = DDGL(C=3, D=3)
    model.fit(X, eps=1e-3, limit=10, rng=45, verbose=False)
    gamma = 0.8

    predictions, scores = model.predict(
        labels, gamma=gamma, return_soft=True
    )
    expected_scores = dense_mixture_reference(
        model, labels, gamma, class_norm=False
    )
    expected_labels = expected_scores.argmax(axis=1)
    expected_labels[labels != -1] = labels[labels != -1]

    np.testing.assert_allclose(scores, expected_scores, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(predictions, expected_labels)
    assert np.isfinite(scores).all()


def test_ddgl_sparse_wrapper_threshold_embedding(wrapper_data):
    X, labels = wrapper_data
    assert_sparse_wrapper_prediction(
        DDGLWrapper,
        {},
        X,
        labels,
        threshold=0.1,
        embedding_kind="threshold",
        class_norm=False,
        class_norm_supported=False,
    )


@pytest.mark.parametrize("bad_value", [np.nan, np.inf], ids=["nan", "inf"])
def test_ddgl_rejects_nonfinite_training_data(dense_mixture_data, bad_value):
    X, _ = dense_mixture_data
    X = X.copy()
    X[0, 0] = bad_value
    model = DDGL(C=3, D=3)

    with pytest.raises(ValueError):
        model.fit(X, eps=1e-3, limit=4, rng=50, verbose=False)
