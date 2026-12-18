import numpy as np
import pytest

from gssl import MiMoLaP
from _test_helpers import labels_on_distinct_components, mimolap_reference


def test_mimolap_local_global_scores_match_dense_reference(mixture_data):
    X = mixture_data
    model = MiMoLaP(C=3, D=2)
    model.fit(X, limit=10, eps=1e-4, rng=37, verbose=False)
    posterior = model.em.pjc.detach().cpu().numpy().copy()
    labels, selected = labels_on_distinct_components(posterior)
    gamma = 0.7

    predictions, scores = model.predict(
        labels, mode="lg", gamma=gamma, return_soft=True
    )
    expected_scores = mimolap_reference(
        model, posterior, labels, selected, "lg", gamma
    )
    expected_labels = expected_scores.argmax(axis=1)
    expected_labels[labels != -1] = labels[labels != -1]

    np.testing.assert_allclose(scores, expected_scores, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(predictions, expected_labels)


def test_mimolap_probability_product_kernel_matches_numpy_reference(mixture_data):
    X = mixture_data
    model = MiMoLaP(C=3, D=2)
    model.fit(X, limit=10, eps=1e-4, rng=57, verbose=False)
    posterior = model.em.pjc.detach().cpu().numpy()
    labels, _ = labels_on_distinct_components(posterior)
    rho = 0.3

    model.predict(labels, rho=rho, mode="lg", return_soft=True)

    means = model.means.detach().cpu().numpy()
    variance = model.variance[0].detach().cpu().numpy()
    pairwise_difference = means[:, None, :] - means[None, :, :]
    mahalanobis_squared = np.sum(
        pairwise_difference**2 / variance[None, None, :], axis=2
    )
    expected = np.exp(-0.25 * rho * mahalanobis_squared)
    expected *= np.prod(variance) ** (0.5 - rho)
    expected *= (2 * np.pi) ** ((0.5 - rho) * model.D)
    expected *= (2 * rho) ** (-0.5 * model.D)

    np.testing.assert_allclose(
        model.W.detach().cpu().numpy(), expected, rtol=2e-8, atol=1e-12
    )
    np.testing.assert_allclose(
        model.W.detach().cpu().numpy(), model.W.T.detach().cpu().numpy()
    )


def test_mimolap_rejects_unknown_mode(mixture_data):
    X = mixture_data
    model = MiMoLaP(C=2, D=2)
    model.fit(X, limit=5, rng=9, verbose=False)
    labels = np.array([0, -1, 1, -1] * 4, dtype=np.int64)

    with pytest.raises(AssertionError):
        model.predict(labels, mode="unknown")


@pytest.mark.parametrize("mode", ["lg", "h"])
def test_mimolap_rejects_all_unlabeled_input(mixture_data, mode):
    X = mixture_data
    model = MiMoLaP(C=3, D=2)
    model.fit(X, limit=8, eps=1e-3, rng=32, verbose=False)
    labels = np.full(len(X), -1, dtype=np.int64)

    with pytest.raises(ValueError):
        model.predict(labels, mode=mode)


def test_mimolap_rejects_zero_probability_product_parameter(mixture_data):
    X = mixture_data
    model = MiMoLaP(C=3, D=2)
    model.fit(X, limit=8, eps=1e-3, rng=33, verbose=False)
    labels, _ = labels_on_distinct_components(model.em.pjc.detach().cpu().numpy())

    with pytest.raises(ValueError):
        model.predict(labels, rho=0.0, mode="lg")


@pytest.mark.parametrize("bad_value", [np.nan, np.inf], ids=["nan", "inf"])
def test_mimolap_rejects_nonfinite_training_data(mixture_data, bad_value):
    X = mixture_data.copy()
    X[0, 0] = bad_value
    model = MiMoLaP(C=3, D=2)

    with pytest.raises(ValueError):
        model.fit(X, limit=4, eps=1e-3, rng=34, verbose=False)
