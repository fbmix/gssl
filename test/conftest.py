from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pytest

from gssl import AGR, DDGL, EAGR, MFAGL, MiMoLaP, fFME, rFME, vGMMGL, vMFAGL


@dataclass(frozen=True)
class MethodCase:
    name: str
    factory: Callable[[], Any]
    fit_predict_kwargs: dict[str, Any]
    predict_kwargs: dict[str, Any]
    rejects_label_mismatch: bool = True


_ANCHOR_FIT = dict(eps=1e-4, limit=30, rng=42, verbose=False)
_MIXTURE_FIT = dict(eps=1e-3, limit=8, rng=42, verbose=False)
_VGL_FIT = dict(
    C_prime=3,
    G=3,
    E=1,
    eps=1e-3,
    limit=8,
    rng=42,
    verbose=False,
)


METHOD_CASES = [
    MethodCase(
        "AGR",
        lambda: AGR(C=3),
        {
            **_ANCHOR_FIT,
            "s": 2,
            "flag": 1,
            "cn": 5,
            "gamma": 1.0,
            "return_soft": True,
        },
        {"s": 2, "flag": 1, "cn": 5, "gamma": 1.0},
    ),
    MethodCase(
        "EAGR",
        lambda: EAGR(C=3),
        {
            **_ANCHOR_FIT,
            "s": 2,
            "beta": 1.0,
            "gamma": 1.0,
            "return_soft": True,
        },
        {"s": 2, "beta": 1.0, "gamma": 1.0},
    ),
    MethodCase(
        "f-FME",
        lambda: fFME(C=3),
        {
            **_ANCHOR_FIT,
            "s": 2,
            "cn": 5,
            "flag": 1,
            "return_soft": True,
        },
        {"s": 2, "cn": 5, "flag": 1},
    ),
    MethodCase(
        "r-FME",
        lambda: rFME(C=3),
        {
            **_ANCHOR_FIT,
            "s": 2,
            "beta": 1.0,
            "return_soft": True,
        },
        {"s": 2, "beta": 1.0},
    ),
    MethodCase(
        "MiMoLaP-LG",
        lambda: MiMoLaP(C=3, D=5),
        {**_MIXTURE_FIT, "mode": "lg", "return_np": True, "return_soft": True},
        {"mode": "lg"},
    ),
    MethodCase(
        "MiMoLaP-H",
        lambda: MiMoLaP(C=3, D=5),
        {**_MIXTURE_FIT, "mode": "h", "return_np": True, "return_soft": True},
        {"mode": "h"},
    ),
    MethodCase(
        "DDGL",
        lambda: DDGL(C=3, D=5),
        {**_MIXTURE_FIT, "return_np": True, "return_soft": True},
        {},
    ),
    MethodCase(
        "MFA-GL",
        lambda: MFAGL(C=3, D=5, H=2),
        {**_MIXTURE_FIT, "return_np": True, "return_soft": True},
        {},
    ),
    MethodCase(
        "v-GMM-GL",
        lambda: vGMMGL(C=5, D=5),
        {**_VGL_FIT, "return_soft": True},
        {},
        rejects_label_mismatch=False,
    ),
    MethodCase(
        "v-MFA-GL",
        lambda: vMFAGL(C=5, D=5, H=2),
        {**_VGL_FIT, "return_soft": True},
        {},
        rejects_label_mismatch=False,
    ),
]


@pytest.fixture(scope="module", params=METHOD_CASES, ids=lambda case: case.name)
def parametrized_method_case(request):
    return request.param


@pytest.fixture(scope="module")
def method_data():
    rng = np.random.default_rng(42)
    centers = np.array(
        [
            [2.0, 2.0, 2.0, 2.0, 2.0],
            [5.0, 4.0, 3.0, 6.0, 2.0],
        ]
    )
    X = np.vstack(
        [
            rng.normal(loc=center, scale=0.2, size=(10, 5))
            for center in centers
        ]
    )
    labels = np.full(len(X), -1, dtype=np.int64)
    labels[[0, 3, 6, 10, 13, 16]] = [0, 0, 0, 1, 1, 1]
    return X, labels


@pytest.fixture
def fixed_anchor_data():
    anchors = np.array(
        [[1.0, 1.0], [3.0, 1.0], [1.0, 3.0], [3.0, 3.0]], dtype=np.float64
    )
    offsets = np.array(
        [[0.2, 0.1], [0.2, -0.1], [-0.2, 0.1], [-0.2, -0.1]],
        dtype=np.float64,
    )
    X = np.vstack((anchors + offsets, anchors + 1.5 * offsets))
    labels = np.array([0, -1, 1, -1, 0, -1, 1, -1], dtype=np.int64)
    return anchors, X, labels


@pytest.fixture
def mixture_data():
    rng = np.random.default_rng(921)
    centers = np.array([[1.5, 2.0], [4.5, 4.0]], dtype=np.float64)
    return np.vstack(
        [rng.normal(center, 0.15, size=(8, 2)) for center in centers]
    )


@pytest.fixture
def dense_mixture_data():
    rng = np.random.default_rng(108)
    X = np.vstack(
        [
            rng.normal([2.0, 2.0, 1.0], 0.2, size=(8, 3)),
            rng.normal([5.0, 4.0, 3.0], 0.2, size=(8, 3)),
        ]
    )
    labels = np.full(len(X), -1, dtype=np.int64)
    labels[[0, 2, 8, 10]] = [0, 0, 1, 1]
    return X, labels


@pytest.fixture
def wrapper_data():
    rng = np.random.default_rng(815)
    centers = np.array([[1.5, 1.0, 2.0], [4.5, 4.0, 5.0]])
    X = np.vstack(
        [rng.normal(center, 0.18, size=(8, 3)) for center in centers]
    )
    labels = np.full(len(X), -1, dtype=np.int64)
    labels[[0, 2, 8, 10]] = [0, 0, 1, 1]
    return X, labels


@pytest.fixture
def vgl_data(mixture_data):
    X = np.column_stack(
        (mixture_data, mixture_data[:, :1], mixture_data[:, :1] * 0.5,
         mixture_data[:, :1] * 1.5)
    )
    labels = np.full(len(X), -1, dtype=np.int64)
    labels[[0, 3, 8, 11]] = [0, 0, 1, 1]
    return X, labels
