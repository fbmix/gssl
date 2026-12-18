import numpy as np
import pytest

from gssl.utils.utils import normalize_labels


@pytest.mark.parametrize(
    "labels, expected, originals",
    [
        ([], [], []),
        (["cat", "dog", "cat"], [0, 1, 0], ["cat", "dog"]),
        ([5, 2, 5, 9], [0, 1, 0, 2], [5, 2, 9]),
        ([None, -1, np.nan], [-1, -1, -1], []),
        (["cat", None, "dog", -1, "cat"], [0, -1, 1, -1, 0], ["cat", "dog"]),
        (["x", 42, "x", 42], [0, 1, 0, 1], ["x", 42]),
    ],
)
def test_normalize_labels(labels, expected, originals):
    normalized, original_labels = normalize_labels(labels)

    np.testing.assert_array_equal(normalized, expected)
    assert normalized.dtype == np.int64
    assert normalized.ndim == 1
    np.testing.assert_array_equal(original_labels, originals)

    mask = normalized != -1
    check_labels = np.array(labels)[mask]
    np.testing.assert_array_equal(original_labels[normalized[mask]], check_labels)


def test_normalize_labels_custom_unlabeled():
    normalized, originals = normalize_labels(
        ["cat", "?", "dog", "?"],
        unlabeled="?",
    )
    np.testing.assert_array_equal(normalized, [0, -1, 1, -1])
    np.testing.assert_array_equal(originals, ["cat", "dog"])


def test_normalize_labels_unhashable_label_raises():
    with pytest.raises(TypeError):
        normalize_labels([["unhashable"]])
