import numpy as np
import pytest

from gssl import AGR, EAGR, fFME, rFME, MiMoLaP, vGMMGL, vMFAGL
from gssl.algorithms.ddglwrapper import DDGL
from gssl.algorithms.mfaglwrapper import MFAGL

from gssl.utils.profiler import (
    Profiler,
    AGRProfiler,
    EAGRProfiler,
    fFMEProfiler,
    rFMEProfiler,
    MiMoLaPProfiler,
    DDGLwrapperProfiler,
    MFAGLwrapperProfiler,
    vGMMGLProfiler,
    vMFAGLProfiler,
)


@pytest.fixture
def test_data():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(20, 5))

    label_train = np.full(X.shape[0], -1, dtype=int)
    label_train[[0, 4, 6, 10, 12, 15, 17]] = [
        0,
        0,
        1,
        0,
        1,
        0,
        1,
    ]

    return X, label_train


def assert_predictions_equal(
    expected,
    actual,
    check_soft_labels=True,
):
    expected_labels, expected_soft = expected
    actual_labels, actual_soft = actual

    np.testing.assert_array_equal(
        actual_labels,
        expected_labels,
    )

    if check_soft_labels:
        np.testing.assert_allclose(
            actual_soft,
            expected_soft,
            rtol=1e-5,  # may vary because of OMP
            atol=1e-8,  # may vary because of OMP
        )


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------


def test_profiler_measure():
    profiler = Profiler()

    result = profiler.measure(
        "test",
        lambda x: x * 2,
        5,
    )

    assert result == 10
    assert "test" in profiler.time
    assert profiler.time["test"] >= 0.0


# ---------------------------------------------------------------------------
# AGR
# ---------------------------------------------------------------------------


def test_agr_profiler_predict(test_data):
    X, label_train = test_data

    algorithm = AGR(C=5)
    profiler = AGRProfiler(C=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    expected = algorithm.predict(
        label_train=label_train,
        s=3,
        flag=1,
        cn=10,
        gamma=1.0,
        return_soft=True,
    )

    actual = profiler.predict(
        label_train=label_train,
        s=3,
        flag=1,
        cn=10,
        gamma=1.0,
        return_soft=True,
    )

    assert_predictions_equal(expected, actual)


# ---------------------------------------------------------------------------
# EAGR
# ---------------------------------------------------------------------------


def test_eagr_profiler_predict(test_data):
    X, label_train = test_data

    algorithm = EAGR(C=5)
    profiler = EAGRProfiler(C=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    expected = algorithm.predict(
        label_train=label_train,
        s=3,
        beta=1.0,
        gamma=1.0,
        return_soft=True,
    )

    actual = profiler.predict(
        label_train=label_train,
        s=3,
        beta=1.0,
        gamma=1.0,
        return_soft=True,
    )

    assert_predictions_equal(expected, actual)


# ---------------------------------------------------------------------------
# fFME
# ---------------------------------------------------------------------------


def test_ffme_profiler_predict(test_data):
    X, label_train = test_data

    algorithm = fFME(C=5)
    profiler = fFMEProfiler(C=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    expected = algorithm.predict(
        label_train=label_train,
        s=3,
        cn=10,
        flag=1,
        ul=1e9,
        uu=0.0,
        mu=1e-3,
        gamma=1.0,
        class_norm=True,
        use_testset=False,
        return_soft=True,
    )

    actual = profiler.predict(
        label_train=label_train,
        s=3,
        cn=10,
        flag=1,
        ul=1e9,
        uu=0.0,
        mu=1e-3,
        gamma=1.0,
        class_norm=True,
        use_testset=False,
        return_soft=True,
    )

    assert_predictions_equal(expected, actual)


# ---------------------------------------------------------------------------
# rFME
# ---------------------------------------------------------------------------


def test_rfme_profiler_predict(test_data):
    X, label_train = test_data

    algorithm = rFME(C=5)
    profiler = rFMEProfiler(C=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    expected = algorithm.predict(
        label_train=label_train,
        s=3,
        beta=1.0,
        ul=1e9,
        uu=0.0,
        mu=1e-3,
        gamma=1.0,
        class_norm=True,
        use_testset=False,
        return_soft=True,
    )

    actual = profiler.predict(
        label_train=label_train,
        s=3,
        beta=1.0,
        ul=1e9,
        uu=0.0,
        mu=1e-3,
        gamma=1.0,
        class_norm=True,
        use_testset=False,
        return_soft=True,
    )

    assert_predictions_equal(expected, actual)


# ---------------------------------------------------------------------------
# MiMoLaP
# ---------------------------------------------------------------------------


def test_mimolap_profiler_predict(test_data):
    X, label_train = test_data

    algorithm = MiMoLaP(C=5, D=5)
    profiler = MiMoLaPProfiler(C=5, D=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    expected = algorithm.predict(
        label_train=label_train,
        rho=0.5,
        gamma=1.0,
        mode="lg",
        return_np=True,
        return_soft=True,
    )

    actual = profiler.predict(
        label_train=label_train,
        rho=0.5,
        gamma=1.0,
        mode="lg",
        return_np=True,
        return_soft=True,
    )

    assert_predictions_equal(expected, actual)


# ---------------------------------------------------------------------------
# DDGLwrapper
# ---------------------------------------------------------------------------


def test_ddglwrapper_profiler_predict(test_data):
    X, label_train = test_data

    algorithm = DDGL(C=2, D=5)
    profiler = DDGLwrapperProfiler(C=2, D=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    expected = algorithm.predict(
        label_train=label_train,
        gamma=1.0,
        threshold=None,
        return_np=True,
        return_soft=True,
    )

    actual = profiler.predict(
        label_train=label_train,
        gamma=1.0,
        threshold=None,
        return_np=True,
        return_soft=True,
    )

    assert_predictions_equal(expected, actual)


# ---------------------------------------------------------------------------
# MFAGLwrapper
# ---------------------------------------------------------------------------


def test_mfaglwrapper_profiler_predict(test_data):
    X, label_train = test_data

    algorithm = MFAGL(C=2, D=5)
    profiler = MFAGLwrapperProfiler(C=2, D=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        rng=42,
        verbose=False,
    )

    expected = algorithm.predict(
        label_train=label_train,
        T=1.0,
        gamma=1.0,
        class_norm=True,
        threshold=None,
        return_np=True,
        return_soft=True,
    )

    actual = profiler.predict(
        label_train=label_train,
        T=1.0,
        gamma=1.0,
        class_norm=True,
        threshold=None,
        return_np=True,
        return_soft=True,
    )

    assert_predictions_equal(expected, actual)


# ---------------------------------------------------------------------------
# VGL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_cls, profiler_cls, check_soft_labels",
    [
        (vGMMGL, vGMMGLProfiler, True),
        (vMFAGL, vMFAGLProfiler, False),
    ],
)
def test_vgl_profiler_predict(test_data, model_cls, profiler_cls, check_soft_labels):
    X, label_train = test_data

    algorithm = model_cls(C=5, D=5)
    profiler = profiler_cls(C=5, D=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        G=3,
        rng=42,
        verbose=False,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        G=3,
        rng=42,
        verbose=False,
    )

    expected = algorithm.predict(
        label_train=label_train,
        gamma=1.0,
        cg_rtol=1e-6,
        cg_maxiter=20,
        class_norm=True,
        min_edge_weight=1e-4,
        return_soft=True,
    )

    actual = profiler.predict(
        label_train=label_train,
        gamma=1.0,
        cg_rtol=1e-6,
        cg_maxiter=20,
        class_norm=True,
        min_edge_weight=1e-4,
        return_soft=True,
    )

    assert_predictions_equal(expected, actual, check_soft_labels)


@pytest.mark.parametrize(
    "model_cls, profiler_cls, check_soft_labels",
    [
        (vGMMGL, vGMMGLProfiler, True),
        (vMFAGL, vMFAGLProfiler, True),
    ],
)
def test_vgl_profiler_predict_inductive(
    test_data, model_cls, profiler_cls, check_soft_labels
):
    X, label_train = test_data

    algorithm = model_cls(C=5, D=5)
    profiler = profiler_cls(C=5, D=5)

    # Both models must be fitted before prediction.
    algorithm.fit(
        X=X,
        eps=1e-4,
        limit=300,
        G=3,
        rng=42,
        verbose=False,
    )
    algorithm.compute_soft_class_matrix(
        label_train=label_train,
        gamma=1.0,
        cg_rtol=1e-6,
        cg_maxiter=20,
        min_edge_weight=1e-4,
    )

    profiler.fit(
        X=X,
        eps=1e-4,
        limit=300,
        G=3,
        rng=42,
        verbose=False,
    )
    profiler.compute_soft_class_matrix(
        label_train=label_train,
        gamma=1.0,
        cg_rtol=1e-6,
        cg_maxiter=20,
        min_edge_weight=1e-4,
    )

    expected = algorithm.predict_inductive(X=X, class_norm=True, return_soft=True)
    actual = profiler.predict_inductive(X=X, class_norm=True, return_soft=True)

    assert_predictions_equal(expected, actual, check_soft_labels)
