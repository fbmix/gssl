# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

import time
import numpy as np
from functools import wraps

from sklearn.cluster import KMeans as kmeans_plusplus
from vamm.utils.init_params import afkmc2, random_data


def init_means(X, init_means, C, seed, verbose=False):
    """
    Initializes mixture means from an array or a supported initialization method.

    Parameters
    ----------
    X : np.ndarray
        Input data used for initialization.
    init_means : np.ndarray or {"afkmc2", "kmeanspp", "random"}
        Initial means or the name of the initialization method.
    C : int
        Number of means to initialize.
    seed : int
        Seed passed to the selected initializer.
    verbose : bool, optional
        Whether to enable verbose output for the initializer. Defaults to False.

    Returns
    -------
    init_means : np.ndarray
        Initialized means.

    Raises
    ------
    RuntimeError
        If `init_means` is not an array or a supported initialization method.
    """
    if type(init_means) is np.ndarray:
        pass
    elif init_means == "afkmc2":
        init_means = afkmc2(X, C, rng=seed, verbose=verbose)[0]
    elif init_means == "kmeanspp":
        init_means = kmeans_plusplus(
            X, n_clusters=C, random_state=seed, n_local_trials=1
        )[0]
    elif init_means == "random":
        init_means = random_data(X, C, rng=seed, verbose=verbose)
    else:
        raise RuntimeError("Initialization method for means unknown.")
    return init_means


class Timer(object):
    """
    A context manager for measuring the execution time of a code block and storing the result in a dictionary.

    Parameters
    ----------
    dictionary : dict
        A dictionary where the elapsed time will be stored.
    name : str
        The key to use in the dictionary for storing the elapsed time.
    """

    def __init__(self, dictionary, name=""):
        self.dictionary = dictionary
        self.name = name

    def __enter__(self):
        """
        Starts the timer.
        """
        self.start = time.monotonic()

    def __exit__(self, type, value, traceback):
        """
        Stops the timer and stores the elapsed time in the dictionary.
        """
        self.dictionary[self.name] = time.monotonic() - self.start


def timer(name=""):
    """
    Creates a decorator that records the execution time of an instance method.

    Parameters
    ----------
    name : str, optional
        Key used to store the elapsed time in `self.time`. Defaults to an empty string.

    Returns
    -------
    decorator : callable
        Decorator that measures the wrapped method and stores its duration in `self.time`.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            with Timer(self.time, name):
                return func(self, *args, **kwargs)

        return wrapper

    return decorator


def normalize_labels(labels, unlabeled=None):
    """Normalize class labels to consecutive integers.

    Parameters
    ----------
    labels : sequence of hashable objects
        Sequence of labels.
    unlabeled : Object, optional
        What is threated as unlabeled. By default, None, -1, and NaN are treated as unlabeled.

    Returns
    -------
    normalized : numpy.ndarray
        Normalized class indices in [0, K-1]. Unlabeled entries are -1.
    original_labels : list
        Original labels in index order. Use ``original_labels[indices]`` to
        map class indices back to there original labels (handle -1 separately).

    Notes
    -----
    Class indices are assigned in order of first appearance.
    """
    if unlabeled is None:
        is_unlabeled = lambda x: (x is None or x == -1 or x != x)
    else:
        is_unlabeled = lambda x: (x == unlabeled)

    indices = {}
    original_labels = []
    normalized = np.full(len(labels), -1, dtype=np.int64)

    for i, label in enumerate(labels):
        if is_unlabeled(label):
            continue
        if label not in indices:
            indices[label] = len(original_labels)
            original_labels.append(label)
        normalized[i] = indices[label]

    return normalized, np.array(original_labels)
