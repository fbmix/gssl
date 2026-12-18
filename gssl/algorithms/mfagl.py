# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

from typing import Any
import numpy.typing as npt
from torch import Tensor

import torch as to
import numpy as np
import pandas as pd

from emmi import Gaussian
from gssl.utils.sanity import check_labels


class MFAGL(Gaussian):
    """
    Mixture of Factor Analyzers based graph learning and label propagation algorithm.

    The MFA-GL algorithm is described in [1]_.

    Parameters
    ----------
    C : int
        Number of components.
    D : int
        Dimensionality of the data.
    H : int, optional
        Dimensionality of the factors. Defaults to 5.
    init_prior : torch.Tensor, npt.NDArray or "flat", optional
        Initial values for the priors of the mixture components. Defaults to "flat", which initializes flat priors `1/C`.
    init_means : torch.Tensor, npt.NDArray, or {"kmeanspp", "random"}, optional
        Initial values for the means of the mixture components. "kmeanspp": k-means++ initialization."random": randomly selected data point. Defaults to "kmeanspp".
    init_A : torch.Tensor, npt.NDArray or "uniform", optional
        Initial values for the factor loading matrices. Defaults to "uniform", which fills the factor loadings with uniform random numbers in [0, 1].
    init_variance : torch.Tensor, npt.NDArray or "data_variance", optional
        Initial values for the diagonal variance. Defaults to "data_variance", which uses the variance of the data.
    reg_covar : float, optional
        Regularization strength for the covariance matrix. Defaults to 1e-6.
    dtype : torch.dtype, optional
        Data type of the model parameters. Defaults to torch.float64.
    device : torch.device, optional
        Device on which the model parameters should be allocated. Defaults to CPU.

    Attributes
    ----------
    Z : torch.Tensor or None
        Dense data-to-component posterior matrix used to construct the graph.
    W : torch.Tensor or None
        Dense weighted graph matrix over mixture components.
    L : torch.Tensor or None
        Dense normalized graph Laplacian over mixture components.
    soft_class_matrix : torch.Tensor or None
        Matrix mapping component to class scores.
    dtype : torch.dtype
        Data type used for graph and label-propagation tensors.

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
        init_prior: to.Tensor | npt.NDArray | str = "flat",
        init_means: to.Tensor | npt.NDArray | str = "afkmc2",
        init_A: to.Tensor | npt.NDArray | str = "uniform",
        init_variance: to.Tensor | npt.NDArray | str = "data_variance",
        reg_covar: float = 1e-6,
        dtype: to.dtype = to.float64,
        device: to.device = None,
    ) -> None:

        Gaussian.__init__(
            self,
            C=C,
            D=D,
            covariance_type="mfa",
            H=H,
            init_prior=init_prior,
            init_means=init_means,
            init_A=init_A,
            init_variance=init_variance,
            shared=True,
            reg_covar=reg_covar,
            dtype=dtype,
            device=device,
        )

        self.Z = None
        self.W = None
        self.L = None
        self.soft_class_matrix = None
        self.dtype = dtype

    def _compute_W(self):
        """
        Computes weighted adjacency matrix of the graph.
        """
        self.W = to.matmul(self.Z.T, self.Z)
        W_diagonal = self.W.diagonal()
        W_diagonal[:] = 0.0

    def _compute_L(self):
        """
        Computes normalized Laplacian matrix of the graph.
        """
        W = self.W
        D = W.sum(dim=1)
        D[D == 0.0] = 1.0
        to.sqrt(D, out=D)
        to.div(1, D, out=D)

        self.L = W.clone()
        self.L *= D[:, None]
        self.L *= D[None, :]
        self.L *= -1
        diag_view = self.L.diagonal()
        diag_view += 1

    def _compute_Y(self, label_train, K):
        """
        Computes indices of labeled samples and label indicator matrix.
        """
        idx_l = to.nonzero(label_train != -1, as_tuple=True)[
            0
        ]  # without as_tuple=True not working!
        one_hot = to.concat(
            (to.eye(K, dtype=self.dtype), to.zeros([1, K], dtype=self.dtype)), axis=0
        )
        Y = one_hot[label_train[idx_l]]
        return Y, idx_l

    def _compute_soft_class_matrix(self, Y, idx_l, gamma=1.0):
        """
        Computes soft class matrix, mapping components to class scores.
        """
        Z, L = self.Z, self.L
        Z = Z[idx_l]

        LM = to.addmm(L, Z.T, Z, beta=gamma)
        diag_view = LM.diagonal()
        diag_view += 1e-6
        cholesky = to.linalg.cholesky(LM)
        RM = Z.T @ Y

        self.soft_class_matrix = to.cholesky_inverse(cholesky) @ RM

    def _compute_labels(self, label_train, class_norm=True):
        soft_labels = to.matmul(self.Z, self.soft_class_matrix)

        if class_norm:
            Lambda = to.sum(soft_labels, dim=0)
            Lambda[Lambda == 0.0] = to.finfo(self.dtype).eps
            to.div(1.0, Lambda, out=Lambda)
            soft_labels *= Lambda[None, :]

        predicted_labels = to.argmax(soft_labels, axis=1)
        predicted_labels[label_train != -1] = label_train[label_train != -1]
        return predicted_labels, soft_labels

    def predict(
        self,
        label_train: Tensor | npt.NDArray,
        label_size: int | None = None,
        K: int = None,
        T: float = 1.0,
        gamma: int = 1.0,
        class_norm: bool = True,
        return_np: bool = True,
        return_soft: bool = False,
    ):
        """
        Performs label prediction (using dense matrices).
        Used, if no threshold or a threshold equal to 0 is set.

        Parameters
        ----------
        label_train : torch.Tensor or npt.NDArray
            The training labels, with `-1` indicating unlabeled instances.
        label_size : int, optional
            The number of labeled samples. If None, it will be inferred from `label_train`.
        K : int, optional
            The number of unique labels or label classes. If None, it will be inferred from `label_train`.
        T : float, optional
            Temperature. Defaults to 1.0.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        return_np : bool, optional
            Whether to return predictions and soft labels as NumPy arrays. Defaults to True.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.

        Returns
        -------
        predicted_labels : torch.Tensor or npt.NDArray
            Predicted labels for all instances.
        soft_labels : torch.Tensor or npt.NDArray, optional
            Soft class labels for all samples. Only returned if `return_soft` is True.

        Notes
        -----
        The `fit` method must be called before using `predict`.
        """
        assert self.em.pjc is not None, "`fit` must be called before `predict`"
        label_train, label_size, K = check_labels(
            label_train, N=self.em.N, label_size=label_size, K=K
        )
        label_train = to.from_numpy(label_train).to(to.int64)

        T = 1.0 if T is None else T
        if not np.isfinite(T) or T <= 0:
            raise ValueError("T must be finite and greater than zero")

        self.em._EM_step(self, fit=False, beta=1 / T)
        self.Z = self.em.pjc
        self._compute_W()
        self._compute_L()

        Y, idx_l = self._compute_Y(label_train, K)
        self._compute_soft_class_matrix(Y, idx_l, gamma=gamma)

        predicted_labels, soft_labels = self._compute_labels(
            label_train, class_norm=class_norm
        )
        predicted_labels = predicted_labels.numpy() if return_np else predicted_labels

        if return_soft:
            soft_labels = soft_labels.numpy() if return_np else soft_labels
            return predicted_labels, soft_labels

        return predicted_labels

    def fit(
        self,
        X: Tensor | npt.NDArray,
        eps: float = 1.0e-4,
        limit: int | None = 1000,
        batch_size: int | None = None,
        save_pjc: bool = True,
        use_pretrainer: bool = True,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ) -> tuple[float, pd.DataFrame]:
        """
        Fits the mixture model.

        Parameters
        ----------
        X : torch.Tensor or npt.NDArray
            The input data.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        limit : int or None, optional
            Maximum number of iterations. Defaults to 1000.
        batch_size : int or None, optional
            Size of mini-batches for training. If None, the entire dataset is used.
        save_pjc : bool, optional
            Whether to save the component posterior probabilities. Defaults to True.
        use_pretrainer : bool, optional
            Whether to use the pretrainer. Defaults to True.
        rng : np.random.Generator, int or None, optional
            Random number generator or seed. Defaults to None.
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
            eps=eps,
            limit=limit,
            batch_size=batch_size,
            save_pjc=save_pjc,
            use_pretrainer=use_pretrainer,
            rng=rng,
            verbose=verbose,
        )

    def fit_predict(
        self,
        X: Tensor | npt.NDArray,
        label_train: Tensor | npt.NDArray,
        eps: float = 1.0e-4,
        limit: int = None,
        batch_size: int = None,
        K: int | None = None,
        gamma: float = 1.0,
        T: float = 1.0,
        class_norm: bool = True,
        rng: np.random.Generator | int | None = None,
        return_np: bool = True,
        return_soft: bool = False,
        verbose: bool = False,
    ):
        """
        Fits the model and predicts the labels for each sample.

        Convenience method; equivalent to calling `fit` followed by `predict`.

        Parameters
        ----------
        X : torch.Tensor or npt.NDArray
            The input data.
        label_train : torch.Tensor or npt.NDArray
            The training labels, with `-1` indicating unlabeled instances.
        eps : float, optional
            Convergence threshold. Defaults to 1.0e-4.
        limit : int or None, optional
            Maximum number of iterations. Defaults to None.
        batch_size : int or None, optional
            Size of mini-batches for training. Defaults to None, which uses the entire dataset.
        K : int, optional
            Number of unique labels or label classes. If None, it will be inferred from `label_train`.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
        T : float, optional
            Temperature. Defaults to 1.0.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.
        rng : np.random.generator or int, optional
            Random number generator or seed. Defaults to None.
        return_np : bool, optional
            Whether to return `predicted_labels` as a np.array or torch.Tensor. Defaults to True.
        verbose : bool, optional
            Whether to print verbose output during the process. Defaults to False.

        Returns
        -------
        predicted_labels : torch.Tensor or npt.NDArray
            Predicted labels for all instances.
        soft_labels : torch.Tensor or npt.NDArray, optional
            Soft class labels for all samples. Only returned if `return_soft` is True.
        """
        self.fit(
            X=X,
            eps=eps,
            limit=limit,
            batch_size=batch_size,
            use_pretrainer=True,
            rng=rng,
            verbose=verbose,
        )
        predicted_labels = self.predict(
            label_train=label_train,
            K=K,
            gamma=gamma,
            T=T,
            class_norm=class_norm,
            return_np=return_np,
            return_soft=return_soft,
        )
        return predicted_labels
