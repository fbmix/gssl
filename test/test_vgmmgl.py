import numpy as np
import pytest

from gssl import vGMMGL
from _test_helpers import vgl_class_matrix_reference, vgl_inductive_reference


def _fit_vgmm(X):
    model = vGMMGL(C=3, D=X.shape[1])
    model.fit(
        X,
        C_prime=2,
        G=2,
        E=1,
        limit=8,
        eps=1e-3,
        rng=61,
        verbose=False,
    )
    return model


def test_vgmmgl_native_class_matrix_matches_dense_reference(vgl_data):
    X, labels = vgl_data
    model = _fit_vgmm(X)

    vgl_class_matrix_reference(model, X, labels)


def test_vgmmgl_inductive_scores_match_python_accumulation(vgl_data):
    X, labels = vgl_data
    model = _fit_vgmm(X)

    vgl_inductive_reference(model, X[[1, 9, 14]], X, labels)


def test_vgmmgl_inductive_prediction_requires_soft_class_matrix():
    model = vGMMGL(C=2, D=2)

    with pytest.raises(AssertionError):
        model.predict_inductive(np.ones((2, 2)))


def test_vgmmgl_missing_class_scores_remain_finite(vgl_data):
    X, _ = vgl_data
    model = _fit_vgmm(X)
    labels = np.full(len(X), -1, dtype=np.int64)
    labels[[0, 3]] = 0

    with pytest.warns(
        UserWarning,
        match="Inferred number of classes",
    ):
        _, scores = model.predict(labels, K=2, return_soft=True)

    assert np.isfinite(scores).all()
    np.testing.assert_array_equal(scores[:, 1], np.zeros(len(X)))
