# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

import numpy as np
import numpy.typing as npt

import cppVGL as cpp
from gssl.utils.sanity import check_labels


class VGL:
    """
    Base class for variational graph learning and label propagation algorithms.

    Attributes
    ----------
    Z : npt.NDArray
        Transformation matrix containing the posteriors.
    W : npt.NDArray
        Graph weight matrix, available after graph initialization.
    L : npt.NDArray
        Normalized graph Laplacian, available after graph initialization.
    """

    def __init__(self):
        self._cppVGL = None

    def _init_cpp(self, K, min_edge_weight):
        self._cppVGL = cpp.VGL(
            self.em._cpp, self.C, self.active, K, self.mask, min_edge_weight
        )

    @property
    def Z(self):
        """
        the transformation matrix `Z`.
        """
        return self.em._cpp.q

    @property
    def W(self):
        """
        the weight matrix `W`.
        """
        return self._cppVGL.W

    @property
    def L(self):
        """
        the normalized Laplacian `L`.
        """
        return self._cppVGL.L

    def _compute_Z(
        self,
        X,
        T: float | None = None,
        batch_size=None,
        device: str = "cpu",
    ):
        if self.inference_model is None:
            self._init_inference_model(device=device)

        T = self._default_T if T is None else T
        Z_values, Z_indices = self.inference_model.topk_posterior(
            X=X,
            k=self.em.C_prime,
            batch_size=batch_size,
            beta=1 / T,
            verbose=False,
        )
        return (Z_values.numpy(), Z_indices.numpy().astype(np.uint64))

    def _hot_posterior(self, T):
        X = self.em.X
        self.em._cpp._E_step(X, self, False, 1 / T)

    def _compute_W(self):
        self._cppVGL.compute_W(False)

    def _compute_L(self):
        self._cppVGL.compute_L()

    def _compute_soft_class_matrix(
        self,
        label_train,
        label_size,
        gamma: float = 1.0,
        cg_rtol: float = 1e-6,
        cg_maxiter: int = 20,
    ):
        self._cppVGL.compute_soft_class_matrix(
            labels=label_train,
            label_size=label_size,
            gamma=gamma,
            cg_rtol=cg_rtol,
            cg_maxiter=cg_maxiter,
        )

    def _predict_transductive(self, K, label_train, class_norm: bool = True):
        N = label_train.shape[0]
        K = K or label_train.max() + 1

        soft_labels = np.zeros([N, K], dtype=np.float64)
        predicted_labels = np.zeros(N, dtype=np.uint64)
        self._cppVGL.predict_on_train(
            soft_labels, predicted_labels, class_norm=class_norm
        )
        predicted_labels[label_train != -1] = label_train[label_train != -1]

        return predicted_labels, soft_labels

    def _predict_inductive(self, Z, K: int, class_norm: bool = True):
        N = Z[0].shape[0]
        soft_labels = np.zeros([N, K], dtype=np.float64)
        predicted_labels = np.zeros(N, dtype=np.uint64)

        self._cppVGL.predict_on_test(
            *Z, soft_labels, predicted_labels, class_norm=class_norm
        )
        return predicted_labels, soft_labels

    def compute_soft_class_matrix(
        self,
        label_train: npt.NDArray,
        label_size: int | None = None,
        K: int | None = None,
        T: float | None = None,
        gamma: float = 1.0,
        cg_rtol: float = 1e-6,
        cg_maxiter: int = 20,
        min_edge_weight: float = 1e-4,
    ):
        """
        Computes the soft class matrix.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels, with `-1` indicating unlabeled instances.
        label_size : int, optional
            The number of labeled samples. If None, it will be inferred from `label_train`.
        K : int, optional
            The number of unique labels or label classes. If None, it will be inferred from `label_train`.
        T : float, optional
            Temperature. Defaults to a temperature based in the data dimensionality.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
        cg_rtol : float, optional
            Relative tolerance for conjugate gradient. Defaults to 1e-6.
        cg_maxiter : int, optional
            Maximum number of iterations for conjugate gradient. Defaults to 20.
        min_edge_weight : float, optional
            Minimum weight of an edge in the graph. Smaller weights get clamped to this value. Defaults to 1e-4.

        Notes
        -----
        The `fit` method must be called before using `compute_soft_class_matrix`.
        """
        assert self.em is not None, "`fit` must be called before `predict`"

        N = self.em.N
        label_train, label_size, K = check_labels(
            label_train, N=N, label_size=label_size, K=K
        )

        T = self._default_T if T is None else T
        if not np.isfinite(T) or T <= 0:
            raise ValueError("T must be finite and greater than zero")
        if not np.isfinite(gamma) or gamma < 0:
            raise ValueError("gamma must be finite and non-negative")
        if not np.isfinite(cg_rtol) or cg_rtol <= 0 or cg_maxiter <= 0:
            raise ValueError("cg_rtol and cg_maxiter must be positive")
        if not np.isfinite(min_edge_weight) or min_edge_weight <= 0:
            raise ValueError("min_edge_weight must be finite and greater than zero")

        self._init_cpp(K, min_edge_weight)
        self._hot_posterior(T)
        self._compute_W()
        self._compute_L()

        self._compute_soft_class_matrix(
            label_train=label_train,
            label_size=label_size,
            gamma=gamma,
            cg_rtol=cg_rtol,
            cg_maxiter=cg_maxiter,
        )

    def predict(
        self,
        label_train: npt.NDArray,
        label_size: int | None = None,
        K: int | None = None,
        T: float | None = None,
        gamma: float = 1.0,
        cg_rtol: float = 1e-6,
        cg_maxiter: int = 20,
        class_norm: bool = True,
        min_edge_weight: float = 1e-4,
        return_soft: bool = False,
    ):
        """
        Performs label prediction for each sample.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels, with `-1` indicating unlabeled instances.
        label_size : int, optional
            The number of labeled samples. If None, it will be inferred from `label_train`.
        K : int, optional
            The number of unique labels or label classes. If None, it will be inferred from `label_train`.
        T : float, optional
            Temperature. Defaults to a temperature based in the data dimensionality.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
        cg_rtol : float, optional
            Relative tolerance for conjugate gradient. Defaults to 1e-6.
        cg_maxiter : int, optional
            Maximum number of iterations for conjugate gradient. Defaults to 20.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        min_edge_weight : float, optional
            Minimum weight of an edge in the graph. Smaller weights get clamped to this value. Defaults to 1e-4.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        soft_labels : npt.NDArray, optional
            Soft class labels for all input samples.
            Only returned if `return_soft` is True.

        Notes
        -----
        The `fit` method must be called before using `predict`.
        """
        self.compute_soft_class_matrix(
            label_train=label_train,
            label_size=label_size,
            K=K,
            T=T,
            gamma=gamma,
            cg_rtol=cg_rtol,
            cg_maxiter=cg_maxiter,
            min_edge_weight=min_edge_weight,
        )
        predicted_labels, soft_labels = self._predict_transductive(
            label_train=label_train, K=K, class_norm=class_norm
        )

        return (predicted_labels, soft_labels) if return_soft else predicted_labels

    def predict_inductive(
        self,
        X: npt.NDArray,
        T: float | None = None,
        class_norm: bool = True,
        batch_size: int | None = None,
        return_soft: bool = False,
        device: str = "cpu",
    ):
        """
        Performs label prediction on unseen data.

        Parameters
        ----------
        X : npt.NDArray
            The input data.
        T : float, optional
            Temperature. Defaults to a temperature based in the data dimensionality.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        batch_size : int, optional
            Number of samples processed per batch by the inference model. If None, the samples are processed using the default batch size.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.
        device : str, optional
            Device used by the inference model, e.g. 'cpu' or 'cuda'. Defaults to 'cpu'.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        soft_labels : npt.NDArray, optional
            Soft class labels for all input samples.
            Only returned if `return_soft` is True.

        Notes
        -----
        The `compute_soft_class_matrix` or `predict` method must be called before using `predict_inductive`.
        """
        assert (
            self._cppVGL is not None and self._cppVGL.soft_class_matrix is not None
        ), "`compute_soft_class_matrix` or `predict` must be called before `predict_inductive`"
        T = self._default_T if T is None else T
        K = self._cppVGL.soft_class_matrix.shape[1]

        Z = self._compute_Z(X, T=T, batch_size=batch_size, device=device)
        predicted_labels, soft_labels = self._predict_inductive(
            Z, K, class_norm=class_norm
        )
        return (predicted_labels, soft_labels) if return_soft else predicted_labels

    def fit_predict(
        self,
        X: npt.NDArray,
        label_train: npt.NDArray,
        C_prime: int = 3,
        G: int = 15,
        E: int = 1,
        eps: list[float] | float = [1.0e-4, 1.0e-4],
        limit: list[int] | int | None = None,
        label_size: int | None = None,
        K: int | None = None,
        T: float | None = None,
        gamma: float = 1.0,
        cg_rtol: float = 1e-6,
        cg_maxiter: int = 20,
        class_norm: bool = True,
        min_edge_weight: float = 1e-4,
        return_soft: bool = False,
        indices: npt.NDArray | None = None,
        use_pretrainer: bool | None = None,
        rng: np.random.generator | int | None = None,
        verbose: bool = False,
    ):
        """
        Fits the model and predicts the labels for each sample.

        Convenience method; equivalent to calling `fit` followed by `predict`.

        Parameters
        ----------
        X : npt.NDArray
            The input data.
        label_train : npt.NDArray
            The array of training labels, with `-1` indicating unlabeled instances.
        C_prime : int, optional
            Number of non-zeros in truncated posterior for variational EM training. Defaults to 3.
        G : int, optional
            Component neighborhood size.. Defaults to 15.
        E : int, optional
           Number of randomly added components. Defaults to 1.
        eps : list[float] or float, optional
            Convergence threshold(s). If a single value is provided, it is applied to both warm-up
            and EM iterations. If a list of two values is provided, the first value is used for
            warm-up iterations and the second value for EM iterations. Defaults to [1.0e-4, 1.0e-4].
        limit : list[int], int, optional
            Limit for the number of iterations. If a single value is provided, it is applied to both warm-up
            and EM iterations. If a list of two values is provided, the first value is used for
            warm-up iterations and the second value for EM iterations. Defaults to None.
        label_size : int, optional
            Number of labeled samples. If None, it will be inferred from `label_train`.
        K : int, optional
            Number of unique labels or label classes. If None, it will be inferred from `label_train`.
        T : float, optional
            Temperature. Defaults to a temperature based in the data dimensionality.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
        cg_rtol : float, optional
            Relative tolerance for conjugate gradient. Defaults to 1e-6.
        cg_maxiter : int, optional
            Maximum number of iterations for conjugate gradient. Defaults to 20.
        class_norm : bool, optional
            Whether to normalize imbalanced skewed class distributions. Defaults to True.
        min_edge_weight : float, optional
            Minimum weight of an edge in the graph. Smaller weights get clamped to this value. Defaults to 1e-4.
        return_soft : bool, optional
            Whether to return the soft labels. Defaults to False.
        indices : npt.NDArray, optional
            Indices of data points uses as seeds. Used for initializing the K-sets and component
            neighborhood. Defaults to None.
        use_pretrainer : bool or None, optional
            Whether to use the pretrainer. If None, the model's `use_pretrainer` value is used.
        rng : np.random.generator or int, optional
            Random number generator or seed. Defaults to None.
        verbose : bool, optional
            Whether to print verbose output during the process. Defaults to False.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        soft_labels : npt.NDArray, optional
            Soft class labels for all input samples.
            Only returned if `return_soft` is True.
        """
        if use_pretrainer is None:
            use_pretrainer = self._use_pretrainer

        self.fit(
            X=X,
            limit=limit,
            rng=rng,
            eps=eps,
            C_prime=C_prime,
            G=G,
            E=E,
            indices=indices,
            use_pretrainer=use_pretrainer,
            verbose=verbose,
        )
        return self.predict(
            label_train=label_train,
            label_size=label_size,
            K=K,
            T=T,
            gamma=gamma,
            cg_rtol=cg_rtol,
            class_norm=class_norm,
            cg_maxiter=cg_maxiter,
            min_edge_weight=min_edge_weight,
            return_soft=return_soft,
        )
