# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import numpy as np
import torch as to
import numpy.typing as npt

from vamm import Gaussian
from emmi import Gaussian as emmiGaussian

from .vgl import VGL


class vGMMGL(Gaussian, VGL):
    """
    Variational Gaussian Mixture Model based graph learning and label propagation algorithm described in [1].

    The v-GMM-GL algorithm is described in [1]_.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Dimensionality of the data.
    init_prior : np.ndarray or "flat", optional
        Initial values for the priors of the mixture components. Defaults to "flat", which initializes flat priors `1/C`.
    init_means : np.ndarray or {"afkmc2", "random"}, optional
        Initial values for the means of the mixture components. "afkmc2": AF-KMC² initialization. "random": randomly selected data point. Defaults to "afkmc2".
    init_variance : np.ndarray or "data_variance", optional
        Initial values for the variance. Defaults to "data_variance", which uses the variance of the data.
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
        init_prior: npt.NDArray | str = "flat",
        init_means: npt.NDArray | str = "afkmc2",
        init_variance: npt.NDArray | str = "data_variance",
        reg_covar: float = 1e-6,
    ) -> None:
        Gaussian.__init__(
            self,
            C=C,
            D=D,
            covariance_type="diagonal",
            flat_prior=False,
            init_prior=init_prior,
            init_means=init_means,
            init_variance=init_variance,
            shared=True,
            reg_covar=reg_covar,
        )
        VGL.__init__(self)
        self._default_T = np.sqrt(D)
        self._use_pretrainer = False
        self.inference_model = None

    def _init_inference_model(self, device="cpu"):
        init_prior = to.from_numpy(self.prior)
        init_means = to.from_numpy(self.means)
        init_variance = to.from_numpy(self.variance)[0]
        dtype = init_prior.dtype

        self.inference_model = emmiGaussian(
            C=self.C,
            D=self.D,
            covariance_type="diagonal",
            init_prior=init_prior,
            init_means=init_means,
            init_variance=init_variance,
            shared=True,
            reg_covar=self.reg_covar,
            dtype=dtype,
            device=device,
        )
