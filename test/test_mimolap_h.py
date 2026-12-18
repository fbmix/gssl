import numpy as np

from gssl import MiMoLaP
from _test_helpers import labels_on_distinct_components, mimolap_reference


def test_mimolap_harmonic_scores_match_dense_reference(mixture_data):
    X = mixture_data
    model = MiMoLaP(C=3, D=2)
    model.fit(X, limit=10, eps=1e-4, rng=37, verbose=False)
    posterior = model.em.pjc.detach().cpu().numpy().copy()
    labels, selected = labels_on_distinct_components(posterior)

    gamma = 0.7
    predictions, scores = model.predict(
        labels, mode="h", gamma=gamma, return_soft=True
    )
    expected_scores = mimolap_reference(
        model, posterior, labels, selected, "h", gamma=gamma
    )
    expected_labels = expected_scores.argmax(axis=1)
    expected_labels[labels != -1] = labels[labels != -1]

    np.testing.assert_allclose(scores, expected_scores, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(predictions, expected_labels)
