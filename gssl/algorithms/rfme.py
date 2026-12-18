# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import numpy.typing as npt

import numpy as np

from scipy.sparse import csr_matrix, diags, identity

from gssl.utils.anchor_embedding import FLAE
from gssl.utils.kmeans import KMeans
from gssl.utils.sanity import check_labels


class rFME(KMeans):
    """
    Reduced Flexible Manifold Embedding

    The reduced Flexible Manifold Embedding (r-FME) algorithm described in [1]_.

    Parameters
    ----------
    C : int
        Number of components.
    D : Ignored
        Dimensionality of the data. Not used, present for API consistency.
    init_means : np.ndarray, optional
        Initial values for the means for k-means. Defaults to vanilla k-means++ initialization.

    Attributes
    ----------
    C : int
        Number of anchor components.
    active : int
        Number of active components; initialized to `C`.
    D : int
        Data dimensionality value supplied to the constructor.
    init_means : np.ndarray or str
        Initialization configuration or values for the anchor means.
    anchor : npt.NDArray
        Anchor means learned by `fit`.
    Z : scipy.sparse.csr_matrix or None
        Sparse data-to-anchor transformation matrix created by `predict`.
    W : scipy.sparse matrix or None
        Weighted graph matrix over anchors, created by `predict`.
    L : scipy.sparse matrix or None
        Graph Laplacian over anchors, created by `predict`.
    projection : np.ndarray or None
        Projection matrix created when prediction is run with `use_testset=True`.
    bias : np.ndarray or None
        Bias vector created when prediction is run with `use_testset=True`.

    References
    ----------
    .. [1] S. Qiu, F. Nie, X. Xu, C. Qing, and D. Xu, "Accelerating flexible manifold
       embedding for scalable semi-supervised learning", TCSVT 29.9, pp. 2786--2795 (2019).
    """

    def __init__(
        self, C: int, D: int = 0, init_means: npt.NDArray | str = "afkmc2"
    ) -> None:
        super().__init__(C, D, init_means)

        self.Z = None
        self.W = None
        self.L = None

        self.projection = None
        self.bias = None

    def _compute_Z(self, s, beta):
        self.Z = FLAE(self.X, self.anchor, s=s, beta=beta)

    def _compute_W(self):
        """
        Computes weighted adjacency matrix of the graph.
        """
        self.W = self.Z.T @ self.Z

    def _compute_L(self):
        """
        Computes normalized Laplacian matrix of the graph.
        """
        W = self.W
        Dt = np.array(W.sum(axis=1)).flatten()
        np.sqrt(Dt, out=Dt)
        np.divide(1, Dt, out=Dt)
        Dt = diags(Dt)

        self.L = identity(W.shape[0])
        self.L -= Dt @ W @ Dt

    def _compute_Y(self, label_train: npt.NDArray, K: int):
        """
        Computes indices of labeled samples and sparse label indicator matrix.
        """
        N = label_train.shape[0]
        idx_l = np.nonzero(label_train != -1)[0]
        label_size = idx_l.shape[0]
        Y = csr_matrix((np.ones(label_size), (idx_l, label_train[idx_l])), shape=(N, K))
        return Y, idx_l

    def _compute_F(
        self,
        Z: csr_matrix,
        Y: csr_matrix,
        para: dict,
        class_norm: bool,
        use_testset: bool = False,
    ):
        """
        Computes prediction matrix.
        """
        anchor = self.anchor.T
        dim, m = anchor.shape

        Xc = anchor - anchor.mean(axis=1, keepdims=True)
        W = np.linalg.solve(Xc @ Xc.T + para["gamma"] * np.eye(dim), Xc)

        n = Y.shape[0]
        u = para["uu"] * np.ones(n)
        u[np.sum(Y, axis=1).A1 == 1] = para["ul"]
        U = diags(u)

        mu_term = (para["mu"] / m) * np.ones((m, m))

        LM = (
            self.L
            + Z.T @ U @ Z
            + para["mu"] * np.eye(m)
            - mu_term
            - para["mu"] * Xc.T @ W
        )
        RM = (Z.T @ U @ Y).todense()

        A = np.linalg.solve(LM, RM)

        F = Z @ A
        F = np.array(F)

        if use_testset:
            self.projection = W @ A
            self.projection = np.array(self.projection)

            self.bias = (A.sum(axis=0) - self.projection.T @ anchor.sum(axis=1)) / m
            self.bias = np.array(self.bias).flatten()

        if class_norm:
            F = F @ np.diag(1 / np.sum(F, axis=0))

        return F

    def _predict_transductive(self, F, label_train):
        predicted_labels = np.argmax(F, axis=1)
        predicted_labels[label_train != -1] = label_train[label_train != -1]
        return predicted_labels

    def predict(
        self,
        label_train: npt.NDArray,
        label_size: int | None = None,
        K: int = None,
        s: int = 3,
        beta: float = 1.0,
        ul: float = 1e9,
        uu: float = 0.0,
        mu: float = 1e-3,
        gamma: float = 1.0,
        class_norm: bool = True,
        use_testset: bool = False,
        return_soft: bool = False,
    ):
        """
        Performs label prediction.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels, with `-1` indicating unlabeled instances.
        label_size : int, optional
            The number of labeled samples. If None, it will be inferred from `label_train`.
        K : int, optional
            The number of unique labels or label classes. If None, it will be inferred from `label_train`.
        s : int, optional
            Number of nearest anchors for each data point. Defaults to 3.
        beta : float, optional
            Regularization parameter for FLAE. Defaults to 1.0.
        ul : float, optional
            Weight for labeled data points. Defaults to 1e9.
        uu : float, optional
            Weight for unlabeled data points. Defaults to 0.0.
        mu : float, optional
            Regularization parameter mu for label propagation. Defaults to 1e-3.
        gamma : float, optional
            Regularization parameter gamma for label propagation. Defaults to 1.0.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        use_testset: bool, optional
            Whether to do calculations to be able to predict label on an unseen testset. If False, these computations are skipped. Defaults to False.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        F : npt.NDArray, optional
            Soft class scores for all input samples. Only returned if `return_soft` is True.

        Notes
        -----
        The `fit` method must be called before using `predict`.
        """
        assert self.em is not None, "`fit` must be called before `predict`"

        label_train, _, K = check_labels(
            label_train, N=self.X.shape[0], label_size=label_size, K=K
        )
        para = {"ul": ul, "uu": uu, "mu": mu, "gamma": gamma}

        self._compute_Z(s, beta)
        self._compute_W()
        self._compute_L()

        Y, _ = self._compute_Y(label_train, K)
        F = self._compute_F(self.Z, Y, para, class_norm, use_testset)

        predicted_labels = self._predict_transductive(F, label_train)

        return (predicted_labels, F) if return_soft else predicted_labels

    def predict_inductive(self, X: npt.NDArray, return_soft: bool = False):
        """
        Performs label prediction on unseen data.

        Parameters
        ----------
        X : npt.NDArray
            The input data.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        F : npt.NDArray, optional
            Soft class scores for all input samples. Only returned if `return_soft` is True.

        Notes
        -----
        The `predict` or `fit_predict` method must be called with `use_testset=True` before using `predict_inductive`.
        """
        assert (
            self.projection is not None and self.bias is not None
        ), "`predict` or `fit_predict` must be called with `use_testset=True` before using `predict_test`"

        F = X @ self.projection + self.bias[None]
        predicted_labels = np.argmax(F, axis=1)
        return (predicted_labels, F) if return_soft else predicted_labels

    def fit_predict(
        self,
        X: npt.NDArray,
        label_train: npt.NDArray,
        eps: float = 1e-4,
        limit: int = 300,
        K: int = None,
        s: int = 3,
        beta: float = 1.0,
        ul: float = 1e9,
        uu: float = 0.0,
        mu: float = 1e-3,
        gamma: float = 1.0,
        class_norm: bool = True,
        use_testset: bool = False,
        return_soft: bool = False,
        rng: np.random.Generator | int | None = None,
        verbose: bool = False,
    ):
        """
        Fits the model and predicts the labels for each sample.

        Convenience method; equivalent to calling `fit` followed by `predict`.

        Parameters
        ----------
        X : np.ndarray
            Input data.
        label_train : npt.NDArray
            The training labels, with `-1` indicating unlabeled instances.
        eps : float, optional
            Convergence tolerance. Defaults to 1e-4.
        limit : int, optional
            Maximum number of iterations. Defaults to 300.
        K : int, optional
            The number of unique labels or label classes. If None, it will be inferred from `label_train`.
        s : int, optional
            Number of nearest anchors for each data point. Defaults to 3.
        beta : float, optional
            Regularization parameter for FLAE. Defaults to 1.0
        ul : float, optional
            Weight for labeled data points. Defaults to 1e9.
        uu : float, optional
            Weight for unlabeled data points. Defaults to 0.0.
        mu : float, optional
            Regularization parameter mu for label propagation. Defaults to 1e-3.
        gamma : float, optional
            Regularization parameter gamma for label propagation. Defaults to 1.0.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        use_testset: bool, optional
            Whether to do calculations to be able to predict label on an unseen testset. If False, these computations are skipped. Defaults to False.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.
        rng : np.random.Generator, int or None, optional
            Random number generator or seed for initialization. Defaults to None, which uses a random seed.
        verbose : bool, optional
            Whether to print progress messages. Defaults to False.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        F : npt.NDArray, optional
            Soft class scores for all input samples. Only returned if `return_soft` is True.
        """
        self.fit(X=X, eps=eps, limit=limit, rng=rng, verbose=verbose)
        return self.predict(
            label_train=label_train,
            K=K,
            s=s,
            beta=beta,
            ul=ul,
            uu=uu,
            mu=mu,
            gamma=gamma,
            class_norm=class_norm,
            use_testset=use_testset,
            return_soft=return_soft,
        )
