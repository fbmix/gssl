# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

from __future__ import annotations

from collections.abc import Callable
import numpy as np
import numpy.typing as npt

import pandas as pd

from .vmfagl import vMFAGL


class vMFAGLens:
    """
    Ensemble implementation of the v-MFA-GL algorithm.

    The v-MFA-GL ensemble algorithm is described in [1]_.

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
    ensemble_size : int
        Number of vMFAGL models in the ensemble.

    References
    ----------
    .. [1] S. Salwig, T. Kahlke and J. Lücke,
       TBA.
    """

    def __init__(
        self,
        C: int,
        D: int,
        H: int = 5,
        ensemble_size: int = 8,
        init_prior: list[npt.NDArray] | str = "flat",
        init_means: list[npt.NDArray] | str = "afkmc2",
        init_A: list[npt.NDArray] | str = "uniform",
        init_variance: list[npt.NDArray] | str = "data_variance",
        reg_covar: float = 1e-6,
    ) -> None:
        init_prior, init_means, init_A, init_variance = self._check_params(
            ensemble_size, init_prior, init_means, init_A, init_variance
        )
        self._ensemble = [
            vMFAGL(
                C=C,
                D=D,
                H=H,
                init_prior=prior,
                init_means=means,
                init_A=A,
                init_variance=variance,
                reg_covar=reg_covar,
            )
            for prior, means, A, variance in zip(
                init_prior, init_means, init_A, init_variance
            )
        ]
        self.ensemble_size = ensemble_size

    def _check_params(
        self, ensemble_size, init_prior, init_means, init_A, init_variance
    ):
        """
        Validates and prepares initialization parameters for each ensemble member.
        """
        params = {
            "init_prior": init_prior,
            "init_means": init_means,
            "init_A": init_A,
            "init_variance": init_variance,
        }
        for name, param in params.items():
            assert isinstance(param, (str, npt.NDArray, list)), (
                f"{name} must be of type str, np.ndarray or list, "
                f"got {type(param).__name__}."
            )
            if isinstance(param, str):
                params[name] = [param] * ensemble_size
            else:
                assert len(param) == ensemble_size, (
                    f"{name} must have length {ensemble_size}, " f"got {len(param)}."
                )
        return tuple(params.values())

    def _check_indices(self, ensemble_size, indices):
        """
        Validates and prepares the indices for each ensemble member.
        """
        assert isinstance(indices, (type(None), npt.NDArray, list)), (
            f"Indices must be of type str, np.ndarray or list, "
            f"got {type(indices).__name__}."
        )
        if isinstance(indices, type(None)):
            indices = [indices] * ensemble_size
        else:
            assert len(indices) == ensemble_size, (
                f"Indices must have length {ensemble_size}, " f"got {len(indices)}."
            )
        return indices

    def _validate_soft_class_matrix(self):
        """Checks whether all ensemble members have a soft class matrix."""
        assert all(
            ensemble._cppVGL is not None
            and ensemble._cppVGL.soft_class_matrix is not None
            for ensemble in self._ensemble
        ), (
            "`compute_soft_class_matrix` or `predict` must be called "
            "before `predict_inductive`"
        )

    def _aggregate_predictions(
        self,
        N: int,
        K: int,
        predict_fn: Callable,
        label_train: npt.NDArray | None = None,
        return_soft: bool = False,
    ):
        """
        Aggregates soft labels across all ensemble members.
        """
        cum_soft_labels = np.zeros((N, K), dtype=np.float64)

        for ensemble in self._ensemble:
            _, soft_labels = predict_fn(ensemble)
            cum_soft_labels += soft_labels

        predicted_labels = np.argmax(cum_soft_labels, axis=1)

        if label_train is not None:
            mask = label_train != -1
            predicted_labels[mask] = label_train[mask]

        return (predicted_labels, cum_soft_labels) if return_soft else predicted_labels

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
        Fits each model in the ensemble.

        Parameters
        ----------
        X : npt.NDArray
            The input data.
        limit : list[int], int or None, optional
            Maximum number of iterations. Defaults to None.
        rng : np.random.Generator, int or None, optional
            Random number generator used to generate a seed for each ensemble member.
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
            Indices used to initialize the component neighborhoods. One set may be provided per ensemble member.
        use_pretrainer : bool, optional
            Whether to use the pretrainer. Defaults to True.
        verbose : bool, optional
            Whether to print verbose output during training. Defaults to False.
        """
        indices = self._check_indices(self.ensemble_size, indices)
        for ensemble, _indices in zip(self._ensemble, indices):
            seed = rng.integers(low=0, high=np.iinfo(np.uint32).max)
            ensemble.fit(
                X=X,
                limit=limit,
                rng=seed,
                eps=eps,
                C_prime=C_prime,
                G=G,
                E=E,
                hard=hard,
                sim_measure=sim_measure,
                indices=_indices,
                use_pretrainer=use_pretrainer,
                verbose=verbose,
            )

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
        Computes the soft class matrix for each ensemble member.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels, with `-1` indicating unlabeled instances.
        label_size : int, optional
            The number of labeled samples. If None, it will be inferred from `label_train`.
        K : int, optional
            The number of unique labels or label classes. If None, it will be inferred from `label_train`.
        T : float, optional
            Temperature. If None, each ensemble member uses its default value.
        gamma : float, optional
            Regularization parameter for label propagation. Defaults to 1.0.
        cg_rtol : float, optional
            Relative tolerance for conjugate gradient. Defaults to 1e-6.
        cg_maxiter : int, optional
            Maximum number of iterations for conjugate gradient. Defaults to 20.
        min_edge_weight : float, optional
            Minimum weight of an edge in the graph. Defaults to 1e-4.

        Notes
        -----
        The `fit` method must be called before using `compute_soft_class_matrix`.
        """
        assert (
            ensemble.em is not None for ensemble in self._ensemble
        ), "`fit` must be called before `compute_soft_class_matrix`"
        for ensemble in self._ensemble:
            ensemble.compute_soft_class_matrix(
                label_train=label_train,
                label_size=label_size,
                K=K,
                T=T,
                gamma=gamma,
                cg_rtol=cg_rtol,
                cg_maxiter=cg_maxiter,
                min_edge_weight=min_edge_weight,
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
            Aggregated soft class labels for all input samples.
            Only returned if `return_soft` is True.

        Notes
        -----
        The `fit` method must be called before using `predict`.
        """
        self._validate_soft_class_matrix()
        N = label_train.shape[0]
        K = K or self._ensemble[0]._cppVGL.soft_class_matrix.shape[1]
        return self._aggregate_predictions(
            N=N,
            K=K,
            label_train=label_train,
            return_soft=return_soft,
            predict_fn=lambda ensemble: ensemble.predict(
                label_train=label_train,
                label_size=label_size,
                K=K,
                T=T,
                gamma=gamma,
                cg_rtol=cg_rtol,
                cg_maxiter=cg_maxiter,
                class_norm=class_norm,
                min_edge_weight=min_edge_weight,
                return_soft=True,
            ),
        )

    def predict_inductive(
        self,
        X: npt.NDArray,
        T: float | None = None,
        class_norm: bool = True,
        batch_size: int | None = None,
        return_soft: bool = False,
        device=None,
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
            Device used by the inference models, e.g. 'cpu' or 'cuda'. Defaults to None.

        Returns
        -------
        predicted_labels: npt.NDArray
            Array of predicted labels for all instances.
        soft_labels : npt.NDArray, optional
            Aggregated soft class labels for all input samples.
            Only returned if `return_soft` is True.

        Notes
        -----
        The `compute_soft_class_matrix` or `predict` method must be called before using `predict_inductive`.
        """
        self._validate_soft_class_matrix()
        N = X.shape[0]
        K = self._ensemble[0]._cppVGL.soft_class_matrix.shape[1]
        return self._aggregate_predictions(
            N=N,
            K=K,
            return_soft=return_soft,
            predict_fn=lambda ensemble: ensemble.predict_inductive(
                X=X,
                T=T,
                class_norm=class_norm,
                batch_size=batch_size,
                return_soft=True,
                device=device,
            ),
        )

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
            Aggregated soft class labels for all input samples.
            Only returned if `return_soft` is True.
        """
        rng = np.random.default_rng(rng)
        indices = self._check_indices(self.ensemble_size, indices)

        N = X.shape[0]
        K = K or label_train.max() + 1

        def fit_and_predict(ensemble, indices):
            seed = rng.integers(low=0, high=np.iinfo(np.uint32).max)
            return ensemble.fit_predict(
                X=X,
                label_train=label_train,
                C_prime=C_prime,
                G=G,
                E=E,
                eps=eps,
                limit=limit,
                label_size=label_size,
                K=K,
                T=T,
                gamma=gamma,
                cg_rtol=cg_rtol,
                cg_maxiter=cg_maxiter,
                class_norm=class_norm,
                min_edge_weight=min_edge_weight,
                return_soft=True,
                indices=indices,
                use_pretrainer=use_pretrainer,
                rng=seed,
                verbose=verbose,
            )

        return self._aggregate_predictions(
            N=N,
            K=K,
            label_train=label_train,
            return_soft=return_soft,
            predict_fn=lambda ensemble: fit_and_predict(
                ensemble,
                indices[self._ensemble.index(ensemble)],
            ),
        )
