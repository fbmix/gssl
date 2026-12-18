# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import numpy.typing as npt

import time
import pandas as pd

import numpy as np

from sklearn.cluster import KMeans as sk_KMeans
from .utils import init_means
from vamm.utils.sanity import check_array


class KMeans:
    """
    Base class to fit k-means to find anchor nodes.
    """

    def __init__(
        self,
        C: int,
        D: int = 0,
        init_means: npt.NDArray | str = "kmeanspp",
    ):
        self.C = C
        self.active = C
        self.D = D

        if type(init_means) == np.ndarray:
            init_means = check_array(init_means, name="init_means", shape=(C, None))
            self.means = init_means
        elif type(init_means) is str:
            self.means = init_means
        else:
            self.means = np.random.default_rng().random((C, D))

        self.em = None

    def fit(
        self,
        X: npt.NDArray,
        eps: float = 1e-4,
        limit: int = 300,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ):
        """
        Fit k-means to the input data to find anchor nodes.

        Parameters
        ----------
        X : np.ndarray
            Input data.
        eps : float, optional
            Convergence tolerance. Defaults to 1e-4.
        limit : int, optional
            Maximum number of iterations. Defaults to 300.
        rng : np.random.Generator, int or None, optional
            Random number generator or seed for initialization. Defaults to None, which uses a random seed.
        verbose : bool, optional
            Whether to print progress messages. Defaults to False.

        Returns
        -------
        objective : float
            the final objective value, k-means inertia per data point
        log : pd.DataFrame
            a DataFrame with training history.
        """
        X = check_array(array=X, name="X", check_C=self.C)
        self.X = X

        N = X.shape[0]
        rng = np.random.default_rng(rng)
        seed = rng.integers(low=0, high=np.iinfo(np.uint32).max)

        self.means = init_means(X, self.means, self.C, seed, verbose)

        self.em = sk_KMeans(
            n_clusters=self.C,
            init=self.means,
            n_init=1,  # to fix warnings
            max_iter=limit,
            tol=eps,
            verbose=verbose,
            random_state=seed,
        )

        tic = time.monotonic()
        self.em.fit(X)
        dt = time.monotonic() - tic

        # TODO: rename anchor to means or means to anchor
        self.anchor = self.em.cluster_centers_
        obj = self.em.inertia_ / X.shape[0]
        N_iter = self.em.n_iter_

        log = pd.DataFrame(
            {
                "i": np.arange(N_iter),
                "active": self.C,
                "M_step": True,
                "objective": np.nan,
                "eval": N * self.C,
                "time": dt / N_iter,
            }
        )
        log.loc[log.index[-1], "objective"] = obj
        return obj, log
