from __future__ import annotations

import warnings
import numpy as np
import torch as to


# def validate_feature_matrix(
#     X,
#     expected_features: int | None = None,
#     min_samples: int = 1,
#     name: str = "X",
# ) -> np.ndarray:
#     if not isinstance(X, np.ndarray):
#         raise TypeError(f"{name} must be a NumPy array")
#     if X.ndim != 2:
#         raise ValueError(f"{name} must be a two-dimensional array")
#     if X.dtype.kind not in "iuf":
#         raise TypeError(f"{name} must contain real numeric values")
#     if X.shape[0] < min_samples:
#         raise ValueError(f"{name} must contain at least {min_samples} samples")
#     if X.shape[1] == 0:
#         raise ValueError(f"{name} must contain at least one feature")
#     if expected_features is not None and X.shape[1] != expected_features:
#         raise ValueError(
#             f"{name} must have {expected_features} features, got {X.shape[1]}"
#         )
#     X = np.ascontiguousarray(X, dtype=np.float64)
#     if not np.isfinite(X).all():
#         raise ValueError(f"{name} must contain only finite values")
#     return X


def check_labels(
    labels,
    N: int = None,
    label_size: int = None,
    K: int | None = None,
) -> tuple[np.ndarray, int]:
    """
    Validates and normalizes a one-dimensional training label array.

    Parameters
    ----------
    labels : np.ndarray or torch.Tensor
        Training labels, where `-1` marks an unlabeled sample.
    N : int, optional
        Expected number of labels.
    label_size : int, optional
        Expected number of labeled samples. If None, it is inferred.
    K : int, optional
        Number of classes. If None, it is inferred from the labels.

    Returns
    -------
    labels : np.ndarray
        Labels converted to a NumPy int64 array.
    label_size : int
        Number of labeled samples.
    K : int
        Number of classes.

    Raises
    ------
    TypeError
        If the labels are not a NumPy array or torch.Tensor, are not one-dimensional,
        or do not contain integer values.
    ValueError
        If the label count, labeled sample count, or class bounds are invalid.
    """
    if isinstance(labels, to.Tensor):
        labels = labels.detach().cpu().numpy()

    if not isinstance(labels, np.ndarray):
        raise TypeError("label_train must be a NumPy array or torch.Tensor")

    if labels.ndim != 1:
        raise ValueError("label_train must be one-dimensional")

    if labels.dtype.kind not in "iu":
        raise TypeError("label_train must contain integer labels")

    if N is not None and labels.shape[0] != N:
        raise ValueError(
            f"label_train must contain {N} labels, got {labels.shape[0]}"
        )

    if labels.dtype.kind == "u" and labels.size and labels.max() > np.iinfo(np.int64).max:
        raise ValueError("label_train contains a label outside int64 range")

    labels = labels.astype(np.int64, copy=False)

    if np.any(labels < -1):
        raise ValueError("label_train values must be -1 or non-negative")

    observed = labels[labels >= 0]
    if label_size is None:
        label_size = observed.size

    if observed.size != label_size:
        raise ValueError(f"Expected {label_size} labeled samples in label_train.")

    label_names = np.unique(observed)
    inferred_K = label_names.size
    if K is None:
        K = inferred_K
    elif (
        isinstance(K, (bool, np.bool_))
        or not isinstance(K, (int, np.integer))
        or K <= 0
    ):
        raise ValueError("K must be a positive integer")

    if label_names.max() + 1  > K:
        raise ValueError(f"label_train contains a label outside [0, {K})")
    
    if inferred_K < K:
        warnings.warn(
            f"Inferred number of classes ({inferred_K}) from the label vector is smaller than the provided number of classes ({K})."
        )
        
    return labels, label_size, K
