# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import numpy.typing as npt

import numpy as np

from scipy.sparse import csr_matrix, diags

from gssl.utils.anchor_embedding import anchor_graph
from gssl.utils.kmeans import KMeans
from gssl.utils.sanity import check_labels


class AGR(KMeans):
    """
    Anchor Graph Regularization.

    The Anchor Graph Regularization (ARG) algorithm described in [1]_.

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
    soft_class_matrix : np.ndarray
        Soft class scores associated with anchors, created by `predict`.

    References
    ----------
    .. [1] W. Liu, J. He, and S. F. Chang, "Large graph construction for scalable
       semi-supervised learning", ICML, pp. 679-686 (2010).
    """

    def __init__(
        self, C: int, D: int = 0, init_means: npt.NDArray | str = "afkmc2"
    ) -> None:
        super().__init__(C, D, init_means)

        self.Z = None
        self.W = None
        self.L = None

    def _compute_Z(self, s, flag, cn):
        self.Z = anchor_graph(self.X, self.anchor, s, flag, cn)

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
        row_sums = self.Z.sum(axis=0).A1
        row_sums = 1 / row_sums
        self.L = W - W @ diags(row_sums) @ W

    def _compute_Y(self, label_train: npt.NDArray):
        """
        Computes indices of labeled samples and sparse label indicator matrix.
        """
        idx_l = np.nonzero(label_train != -1)[0]
        label_size = idx_l.shape[0]
        Y = csr_matrix(
            (np.ones(label_size), (np.arange(label_size), label_train[idx_l]))
        )
        return Y, idx_l

    def _compute_soft_class_matrix(
        self, Y: csr_matrix, idx_l: npt.NDArray, gamma: float = 1.0
    ):
        """
        Computes soft class matrix, mapping components to class scores.
        """
        Zl = self.Z[idx_l]

        # Regularization
        LM = Zl.T @ Zl + gamma * self.L
        LM += diags(1e-6 * np.ones(self.C))
        RM = Zl.T @ Y

        self.soft_class_matrix = np.linalg.inv(LM.todense()) @ RM

    def _predict_transductive(self, label_train):
        soft_labels = np.array(self.Z @ self.soft_class_matrix)
        soft_labels = soft_labels @ np.diag(1 / np.sum(soft_labels, axis=0))

        predicted_labels = np.argmax(soft_labels, axis=1)
        predicted_labels[label_train != -1] = label_train[label_train != -1]
        return predicted_labels, soft_labels

    def predict(
        self,
        label_train: npt.NDArray,
        label_size: int | None = None,
        K: int = None,
        s: int = 3,
        flag: int = 1,
        cn: int = 10,
        gamma: float = 1.0,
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
        flag : int, optional
            Flag for anchor graph construction: 0 for Gaussian kernel-defined weights, 1 for LAE-optimized weights. Defaults to 1.
        cn : int, optional
            Number of iterations for LAE. Defaults to 10.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        soft_labels : npt.NDArray, optional
            Soft class labels for all input samples. Only returned if `return_soft` is True.

        Notes
        -----
        The `fit` method must be called before using `predict`.
        """
        assert self.em is not None, "`fit` must be called before `predict`"

        label_train, _, _ = check_labels(
            label_train, N=self.X.shape[0], label_size=label_size, K=K
        )

        # Construct Graph
        self._compute_Z(s, flag, cn)
        self._compute_W()
        self._compute_L()

        # Compute Soft Class Matrix
        Y, idx_l = self._compute_Y(label_train)
        self._compute_soft_class_matrix(Y, idx_l, gamma)

        predicted_labels, soft_labels = self._predict_transductive(label_train)

        return (predicted_labels, soft_labels) if return_soft else predicted_labels

    def fit_predict(
        self,
        X: npt.NDArray,
        label_train: npt.NDArray,
        eps: float = 1e-4,
        limit: int = 300,
        s: int = 3,
        flag: int = 1,
        cn: int = 10,
        gamma: float = 1.0,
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
        s : int, optional
            Number of nearest anchors for each data point. Defaults to 3.
        flag : int, optional
            Flag for anchor graph construction: 0 for Gaussian kernel-defined weights, 1 for LAE-optimized weights. Defaults to 1.
        cn : int, optional
            Number of iterations for LAE. Defaults to 10.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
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
        soft_labels : npt.NDArray, optional
            Soft class labels for all input samples. Only returned if `return_soft` is True.
        """
        self.fit(X=X, eps=eps, limit=limit, rng=rng, verbose=verbose)
        return self.predict(
            label_train=label_train,
            s=s,
            flag=flag,
            cn=cn,
            gamma=gamma,
            return_soft=return_soft,
        )
