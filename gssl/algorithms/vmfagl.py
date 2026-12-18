# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import numpy as np
import torch as to
import numpy.typing as npt

import pandas as pd

from vamm import Gaussian
from emmi import Gaussian as emmiGaussian

from .vgl import VGL


class vMFAGL(Gaussian, VGL):
    """
    Variational Mixture of Factor Analyzers based graph learning and label propagation algorithm.

    The v-MFA-GL algorithm is described in [1]_.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Dimensionality of the data.
    H : int, optional
        Dimensionality of the factors. Defaults to 5.
    init_prior : np.ndarray or "flat", optional
        Initial values for the priors of the mixture components. Defaults to "flat", which initializes flat priors `1/C`.
    init_means : np.ndarray or {"afkmc2", "random"}, optional
        Initial values for the means of the mixture components. "afkmc2": AF-KMC² initialization. "random": randomly selected data point. Defaults to "afkmc2".
    init_A : np.ndarray or "random", optional
        Initial values for the factor loading matrices. Defaults to "random", which fills the factor loadings with uniform random numbers in [0, 1].
    init_variance : np.ndarray or "data_variance", optional
        Initial values for the diagonal variance. Defaults to "data_variance", which uses the variance of the data.
    reg_covar : float, optional
        Regularization strength for the covariance matrix. Defaults to 1e-6.

    Attributes
    ----------
    inference_model : emmi.Gaussian or None
        Inference model initialized from the fitted mixture parameters when inductive prediction is requested.
    Z : npt.NDArray or None
        Posterior transformation matrix exposed by the VGL base class after fitting.
    W : npt.NDArray or None
        Graph weight matrix exposed by the VGL base class after graph initialization.
    L : npt.NDArray or None
        Normalized graph Laplacian exposed by the VGL base class after graph initialization.

    References
    ----------
    .. [1] S. Salwig, T. Kahlke and J. Lücke, "Variational Graph-Based Semi-Supervised Learning",
       Pattern Recognition 183, p. 115073 (2027).
    """

    def __init__(
        self,
        C: int,
        D: int,
        H: int = 5,
        init_prior: npt.NDArray | str = "flat",
        init_means: npt.NDArray | str = "afkmc2",
        init_A: npt.NDArray | str = "uniform",
        init_variance: npt.NDArray | str = "data_variance",
        reg_covar: float = 1e-6,
    ) -> None:
        Gaussian.__init__(
            self,
            C=C,
            D=D,
            covariance_type="mfa",
            H=H,
            flat_prior=False,
            init_prior=init_prior,
            init_means=init_means,
            init_A=init_A,
            init_variance=init_variance,
            shared=True,
            reg_covar=reg_covar,
        )
        VGL.__init__(self)
        self._default_T = D
        self._use_pretrainer = True
        self.inference_model = None

    def _init_inference_model(self, device: str = "cpu"):
        init_prior = to.from_numpy(self.prior)
        init_means = to.from_numpy(self.means)
        init_A = to.from_numpy(self.A)
        init_variance = to.from_numpy(self.variance)[0]
        dtype = init_prior.dtype

        self.inference_model = emmiGaussian(
            C=self.C,
            D=self.D,
            covariance_type="mfa",
            H=self.H,
            init_prior=init_prior,
            init_means=init_means,
            init_A=init_A,
            init_variance=init_variance,
            shared=True,
            reg_covar=self.reg_covar,
            dtype=dtype,
            device=device,
        )

    def fit(
        self,
        X: npt.NDArray,
        limit: list[int] | int | None = None,
        rng: np.random.generator | int | None = None,
        eps: list[float] | float = [1.0e-4, 1.0e-4],
        C_prime: int = 3,
        G: int = 15,
        E: int = 1,
        hard: bool = False,
        sim_measure: str = "KL",
        indices: npt.NDArray | None = None,
        use_pretrainer: bool = True,
        verbose: bool = False,
    ) -> tuple[float, pd.DataFrame]:
        """
        Fits the variational mixture model.

        Parameters
        ----------
        X : npt.NDArray
            The input data.
        limit : list[int], int or None, optional
            Maximum number of iterations. Defaults to None.
        rng : np.random.Generator, int or None, optional
            Random number generator or seed. Defaults to None.
        eps : list[float] or float, optional
            Convergence threshold(s). Defaults to [1.0e-4, 1.0e-4].
        C_prime : int, optional
            Number of non-zero entries in the truncated posterior. Defaults to 3.
        G : int, optional
            Component neighborhood size. Defaults to 15.
        E : int, optional
            Number of randomly added components. Defaults to 1.
        hard : bool, optional
            Whether to use hard assignments. Defaults to False.
        sim_measure : str, optional
            Similarity measure used by the training algorithm. Defaults to "KL".
        indices : npt.NDArray or None, optional
            Indices used to initialize the component neighborhoods. Defaults to None.
        use_pretrainer : bool, optional
            Whether to use the pretrainer. Defaults to True.
        verbose : bool, optional
            Whether to print verbose output during training. Defaults to False.

        Returns
        -------
        objective : float
            The final objective value.
        log : pd.DataFrame
            The training history.
        """
        return Gaussian.fit(
            self,
            X=X,
            limit=limit,
            rng=rng,
            eps=eps,
            C_prime=C_prime,
            G=G,
            E=E,
            hard=hard,
            sim_measure=sim_measure,
            indices=indices,
            use_pretrainer=use_pretrainer,
            verbose=verbose,
        )
