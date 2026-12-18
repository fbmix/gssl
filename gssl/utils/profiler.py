from __future__ import annotations

import numpy.typing as npt
from torch import Tensor

import time
import numpy as np
import torch as to


from gssl import AGR, EAGR, fFME, rFME, MiMoLaP, vGMMGL, vMFAGL
from gssl.algorithms.ddglwrapper import DDGL
from gssl.algorithms.mfaglwrapper import MFAGL


class Profiler:
    def __init__(self):
        """Initialize dictionaries for measured durations and non-zero counts."""
        self.time = {}
        self.nnz = {}

    def measure(self, name, func, *args, **kwargs):
        """
        Measure a function call and store its elapsed time.

        Parameters
        ----------
        name : str
            Key used to store the elapsed time in `self.time`.
        func : callable
            Function to call.
        *args
            Positional arguments passed to `func`.
        **kwargs
            Keyword arguments passed to `func`.

        Returns
        -------
        object
            The result returned by `func`.
        """
        start = time.perf_counter()
        result = func(*args, **kwargs)
        self.time[name] = time.perf_counter() - start
        return result


class AGRProfiler(AGR, Profiler):
    def __init__(self, *args, **kwargs):
        AGR.__init__(self, *args, **kwargs)
        Profiler.__init__(self)

    def predict(
        self,
        label_train: npt.NDArray,
        K: int = None,
        s: int = 3,
        flag: int = 1,
        cn: int = 10,
        gamma: float = 1.0,
        return_soft: bool = False,
    ):
        """
        Run AGR prediction while recording timings and matrix non-zero counts.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels.
        K : int, optional
            The number of label classes.
        s : int, optional
            Number of nearest anchors for each data point.
        flag : int, optional
            Anchor graph construction option.
        cn : int, optional
            Number of LAE iterations.
        gamma : float, optional
            Regularization parameter for label propagation.
        return_soft : bool, optional
            Whether to also return soft class scores.

        Returns
        -------
        predicted_labels : npt.NDArray
            Predicted labels.
        soft_labels : npt.NDArray, optional
            Soft class scores, returned when `return_soft` is True.

        Prediction options follow the AGR method; `return_soft` also returns
        the soft class scores when True.
        """
        if self.L is None:
            self.measure("time_Z", self._compute_Z, s, flag, cn)
            self.nnz["nnz_Z"] = self.Z.nnz  # Should be N*s

            self.measure("time_W", self._compute_W)
            self.measure("time_L", self._compute_L)

            self.nnz["nnz_L"] = self.L.nnz

        Y, idx_l = self.measure("time_Y", self._compute_Y, label_train)
        self.measure("time_A", self._compute_soft_class_matrix, Y, idx_l, gamma)
        predicted_labels, soft_labels = self.measure(
            "time_predict", self._predict_transductive, label_train
        )

        return (predicted_labels, soft_labels) if return_soft else predicted_labels


class EAGRProfiler(EAGR, Profiler):
    def __init__(self, *args, **kwargs):
        EAGR.__init__(self, *args, **kwargs)
        Profiler.__init__(self)

    def predict(
        self,
        label_train: npt.NDArray,
        K: int = None,
        s: int = 3,
        beta: float = 1.0,
        gamma: float = 1.0,
        return_soft: bool = False,
    ):
        """
        Run EAGR prediction while recording timings and matrix non-zero counts.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels.
        K : int, optional
            The number of label classes.
        s : int, optional
            Number of nearest anchors for each data point.
        beta : float, optional
            Weighting parameter for anchor embedding.
        gamma : float, optional
            Regularization parameter for label propagation.
        return_soft : bool, optional
            Whether to also return soft class scores.

        Returns
        -------
        predicted_labels : npt.NDArray
            Predicted labels.
        soft_labels : npt.NDArray, optional
            Soft class scores, returned when `return_soft` is True.

        Prediction options follow the EAGR method; `return_soft` also returns
        the soft class scores when True.
        """
        if self.L is None:
            self.measure("time_Z", self._compute_Z, s, beta)
            self.nnz["nnz_Z"] = self.Z.nnz  # Should be N*s

            self.measure("time_W", self._compute_W)
            self.measure("time_L", self._compute_L)

            self.nnz["nnz_L"] = self.L.nnz

        Y, idx_l = self.measure("time_Y", self._compute_Y, label_train)
        self.measure("time_A", self._compute_soft_class_matrix, Y, idx_l, gamma)
        predicted_labels, soft_labels = self.measure(
            "time_predict", self._predict_transductive, label_train
        )

        return (predicted_labels, soft_labels) if return_soft else predicted_labels


class fFMEProfiler(fFME, Profiler):
    def __init__(self, *args, **kwargs):
        fFME.__init__(self, *args, **kwargs)
        Profiler.__init__(self)

    def predict(
        self,
        label_train: npt.NDArray,
        K: int = None,
        s: int = 3,
        cn: int = 10,
        flag: int = 1,
        ul: float = 1e9,
        uu: float = 0.0,
        mu: float = 1e-3,
        gamma: float = 1.0,
        class_norm: bool = True,
        use_testset: bool = False,
        return_soft: bool = False,
    ):
        """
        Run fFME prediction while recording timings and the embedding's
        non-zero count.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels.
        K : int, optional
            The number of label classes.
        s : int, optional
            Number of nearest anchors for each data point.
        cn : int, optional
            Number of LAE iterations.
        flag : int, optional
            Anchor graph construction option.
        ul : float, optional
            Weight for labeled samples.
        uu : float, optional
            Weight for unlabeled samples.
        mu : float, optional
            Regularization parameter.
        gamma : float, optional
            Regularization parameter for label propagation.
        class_norm : bool, optional
            Whether to normalize class scores.
        use_testset : bool, optional
            Whether to prepare for inductive prediction.
        return_soft : bool, optional
            Whether to also return the class-score matrix.

        Returns
        -------
        predicted_labels : npt.NDArray
            Predicted labels.
        F : npt.NDArray, optional
            Class-score matrix, returned when `return_soft` is True.

        Prediction options follow the fFME method; `return_soft` also returns
        the computed class-score matrix.
        """
        K = int(np.max(label_train)) + 1 if K is None else K
        para = {"ul": ul, "uu": uu, "mu": mu, "gamma": gamma}

        if self.Z is None:
            self.measure("time_Z", self._compute_Z, s, flag, cn)
            self.nnz["nnz_Z"] = self.Z.nnz

        Y, _ = self.measure("time_Y", self._compute_Y, label_train, K)
        F = self.measure(
            "time_fFME",
            self._compute_F,
            self.X,
            self.Z,
            Y,
            para,
            class_norm,
            use_testset,
        )
        predicted_labels = self.measure(
            "time_predict", self._predict_transductive, F, label_train
        )

        return (predicted_labels, F) if return_soft else predicted_labels


class rFMEProfiler(rFME, Profiler):
    def __init__(self, *args, **kwargs):
        rFME.__init__(self, *args, **kwargs)
        Profiler.__init__(self)

    def predict(
        self,
        label_train: npt.NDArray,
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
        Run rFME prediction while recording timings and matrix non-zero counts.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels.
        K : int, optional
            The number of label classes.
        s : int, optional
            Number of nearest anchors for each data point.
        beta : float, optional
            Weighting parameter for anchor embedding.
        ul : float, optional
            Weight for labeled samples.
        uu : float, optional
            Weight for unlabeled samples.
        mu : float, optional
            Regularization parameter.
        gamma : float, optional
            Regularization parameter for label propagation.
        class_norm : bool, optional
            Whether to normalize class scores.
        use_testset : bool, optional
            Whether to prepare for inductive prediction.
        return_soft : bool, optional
            Whether to also return the class-score matrix.

        Returns
        -------
        predicted_labels : npt.NDArray
            Predicted labels.
        F : npt.NDArray, optional
            Class-score matrix, returned when `return_soft` is True.

        Prediction options follow the rFME method; `return_soft` also returns
        the computed class-score matrix.
        """
        K = int(np.max(label_train)) + 1 if K is None else K
        para = {"ul": ul, "uu": uu, "mu": mu, "gamma": gamma}

        if self.Z is None:
            self.measure("time_Z", self._compute_Z, s, beta)
            self.nnz["nnz_Z"] = self.Z.nnz

            self.measure("time_W", self._compute_W)
            self.measure("time_L", self._compute_L)

            self.nnz["nnz_L"] = self.L.nnz

        Y, _ = self.measure("time_Y", self._compute_Y, label_train, K)
        F = self.measure(
            "time_fFME",
            self._compute_F,
            self.Z,
            Y,
            para,
            class_norm,
            use_testset,
        )
        predicted_labels = self.measure(
            "time_predict", self._predict_transductive, F, label_train
        )

        return (predicted_labels, F) if return_soft else predicted_labels


class MiMoLaPProfiler(MiMoLaP, Profiler):
    def __init__(self, *args, **kwargs):
        MiMoLaP.__init__(self, *args, **kwargs)
        Profiler.__init__(self)

    def predict(
        self,
        label_train: Tensor | npt.NDArray,
        K: int = None,
        rho: float = 0.5,
        gamma: int = 1.0,
        mode: str = "lg",
        return_np: bool = True,
        return_soft: bool = False,
    ):
        """
        Run MiMoLaP prediction while recording timings and matrix non-zero counts.

        Parameters
        ----------
        label_train : torch.Tensor or npt.NDArray
            The training labels.
        K : int, optional
            The number of label classes.
        rho : float, optional
            Parameter used to compute graph weights.
        gamma : float, optional
            Regularization parameter for label propagation.
        mode : {"lg", "h"}
            MiMoLaP propagation variant.
        return_np : bool, optional
            Whether to return predictions and soft labels as NumPy arrays.
        return_soft : bool, optional
            Whether to also return soft class labels.

        Returns
        -------
        predicted_labels : torch.Tensor or npt.NDArray
            Predicted labels.
        soft_labels : torch.Tensor or npt.NDArray, optional
            Soft class labels, returned when `return_soft` is True.

        Prediction options follow the MiMoLaP method; `return_soft` also
        returns the soft class labels.
        """
        assert self.em.pjc is not None, "`fit` must be called before `predict`"
        assert mode.lower() in ("lg", "h")
        label_train = (
            to.from_numpy(label_train).to(to.int64)
            if isinstance(label_train, np.ndarray)
            else label_train
        )
        if K is None:
            K = to.max(label_train) + 1

        if self.W is None:
            self.measure("time_W", self._compute_W, rho=rho)

        Y, idx_l = self.measure("time_Y", self._compute_Y, label_train, K)

        if mode.lower() in ("lg",):
            if self.S is None:
                self.measure("time_L", self._compute_S)
            self.measure("time_A", self._compute_F_LG, Y, idx_l, gamma)

        elif mode.lower() in ("h",):
            if self.L is None:
                self.measure("time_L", self._compute_L)
            self.measure("time_A", self._compute_F_H, Y, idx_l, K)

        self.nnz["nnz_L"] = self.C**2  # In the case of MiMoLaP^LG, L is S

        predicted_labels, soft_labels = self.measure(
            "time_predict", self.predict_transductive, label_train
        )

        predicted_labels = predicted_labels.numpy() if return_np else predicted_labels

        if return_soft:
            soft_labels = soft_labels.numpy() if return_np else soft_labels
            return predicted_labels, soft_labels

        return predicted_labels


class DDGLwrapperProfiler(DDGL, Profiler):
    def __init__(self, *args, **kwargs):
        DDGL.__init__(self, *args, **kwargs)
        Profiler.__init__(self)

    def predict(
        self,
        label_train: Tensor | npt.NDArray,
        K: int = None,
        gamma: int = 1.0,
        threshold: float | str = None,
        return_np: bool = True,
        return_soft: bool = False,
    ):
        """
        Run DDGL prediction while recording timings and matrix non-zero counts.

        Parameters
        ----------
        label_train : torch.Tensor or npt.NDArray
            The training labels.
        K : int, optional
            The number of label classes.
        gamma : float, optional
            Regularization parameter for label propagation.
        threshold : float or str, optional
            Graph sparsification threshold.
        return_np : bool, optional
            Whether to return predictions and soft labels as NumPy arrays.
        return_soft : bool, optional
            Whether to also return soft class labels.

        Returns
        -------
        predicted_labels : torch.Tensor or npt.NDArray
            Predicted labels.
        soft_labels : torch.Tensor or npt.NDArray, optional
            Soft class labels, returned when `return_soft` is True.

        Prediction options follow the DDGL wrapper; `return_soft` also returns
        the soft class labels.
        """
        assert self.em.pjc is not None, "`fit` must be called before `predict`"

        if threshold in (None, 0.0):
            self._GL = self._GLdense
            label_train = (
                to.from_numpy(label_train).to(to.int64)
                if isinstance(label_train, np.ndarray)
                else label_train
            )
        else:
            threshold = 1 / self.C if threshold == "1/C" else threshold
            self._GL = self._GLsparse
        K = K or label_train.max() + 1

        if self._GL.Z is None:
            if self._GL is self._GLsparse:
                self._GL.Z = self.measure(
                    "time_Z", self._GL._compute_Z, self.em.pjc, threshold
                )
            else:
                self._GL.Z = self.em.pjc

            self.nnz["nnz_Z"] = (
                self.C * label_train.shape[0]
                if self._GL is self._GLdense
                else self._GL.Z.nnz
            )
            self.measure("time_W", self._GL._compute_W)
            self.measure("time_L", self._GL._compute_L)

            self.nnz["nnz_L"] = (
                self.C**2 if self._GL is self._GLdense else self._GL.L.nnz
            )

        Y, idx_l = self.measure("time_Y", self._GL._compute_Y, label_train, K)
        self.measure(
            "time_A", self._GL._compute_soft_class_matrix, Y, idx_l, gamma=gamma
        )
        predicted_labels, soft_labels = self.measure(
            "time_predict", self._GL._compute_labels, label_train
        )
        predicted_labels = (
            predicted_labels.numpy()
            if isinstance(predicted_labels, Tensor) and return_np
            else predicted_labels
        )

        if return_soft:
            soft_labels = (
                soft_labels.numpy()
                if isinstance(predicted_labels, Tensor) and return_np
                else soft_labels
            )
            return predicted_labels, soft_labels

        return predicted_labels


class MFAGLwrapperProfiler(MFAGL, Profiler):
    def __init__(self, *args, **kwargs):
        MFAGL.__init__(self, *args, **kwargs)
        Profiler.__init__(self)

    def predict(
        self,
        label_train: Tensor | npt.NDArray,
        K: int = None,
        T: float = 1.0,
        gamma: int = 1.0,
        class_norm: bool = True,
        threshold: float | str = None,
        return_np: bool = True,
        return_soft: bool = False,
    ):
        """
        Run MFAGL prediction while recording timings and matrix non-zero counts.

        Parameters
        ----------
        label_train : torch.Tensor or npt.NDArray
            The training labels.
        K : int, optional
            The number of label classes.
        T : float, optional
            Temperature.
        gamma : float, optional
            Regularization parameter for label propagation.
        class_norm : bool, optional
            Whether to normalize class scores.
        threshold : float or str, optional
            Graph sparsification threshold.
        return_np : bool, optional
            Whether to return predictions and soft labels as NumPy arrays.
        return_soft : bool, optional
            Whether to also return soft class labels.

        Returns
        -------
        predicted_labels : torch.Tensor or npt.NDArray
            Predicted labels.
        soft_labels : torch.Tensor or npt.NDArray, optional
            Soft class labels, returned when `return_soft` is True.

        Prediction options follow the MFAGL wrapper; `return_soft` also returns
        the soft class labels.
        """
        assert self.em.pjc is not None, "`fit` must be called before `predict`"
        if threshold in (None, 0.0):
            self._GL = self._GLdense
            label_train = (
                to.from_numpy(label_train).to(to.int64)
                if isinstance(label_train, np.ndarray)
                else label_train
            )
        else:
            threshold = 1 / self.C if threshold == "1/C" else threshold
            self._GL = self._GLsparse
        K = K or label_train.max() + 1
        T = 1.0 if T is None else T

        if self._GL.Z is None:

            self.measure(
                "time_hot_posterior", self.em._EM_step, self, fit=False, beta=1 / T
            )

            if self._GL is self._GLsparse:
                self._GL.Z = self.measure(
                    "time_Z", self._GL._compute_Z, self.em.pjc, threshold
                )
            else:
                self._GL.Z = self.em.pjc

            self.nnz["nnz_Z"] = (
                self.C * label_train.shape[0]
                if self._GL is self._GLdense
                else self._GL.Z.nnz
            )
            self.measure("time_W", self._GL._compute_W)
            self.measure("time_L", self._GL._compute_L)

            self.nnz["nnz_L"] = (
                self.C**2 if self._GL is self._GLdense else self._GL.L.nnz
            )

        Y, idx_l = self.measure("time_Y", self._GL._compute_Y, label_train, K)
        self.measure(
            "time_A", self._GL._compute_soft_class_matrix, Y, idx_l, gamma=gamma
        )
        predicted_labels, soft_labels = self.measure(
            "time_predict",
            self._GL._compute_labels,
            label_train,
            class_norm=class_norm,
        )
        predicted_labels = (
            predicted_labels.numpy()
            if isinstance(predicted_labels, Tensor) and return_np
            else predicted_labels
        )

        if return_soft:
            soft_labels = (
                soft_labels.numpy()
                if isinstance(predicted_labels, Tensor) and return_np
                else soft_labels
            )
            return predicted_labels, soft_labels

        return predicted_labels


class VGLProfiler(Profiler):
    def __init__(self):
        Profiler.__init__(self)
        self.Z_test = None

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
        Run transductive VGL prediction while recording timings and matrix
        non-zero counts.

        Parameters
        ----------
        label_train : npt.NDArray
            The training labels.
        label_size : int, optional
            The number of labeled samples.
        K : int, optional
            The number of label classes.
        T : float, optional
            Temperature.
        gamma : float, optional
            Regularization parameter for label propagation.
        cg_rtol : float, optional
            Relative tolerance for conjugate gradient.
        cg_maxiter : int, optional
            Maximum number of conjugate-gradient iterations.
        class_norm : bool, optional
            Whether to normalize class scores.
        min_edge_weight : float, optional
            Minimum graph edge weight.
        return_soft : bool, optional
            Whether to also return soft class labels.

        Returns
        -------
        predicted_labels : npt.NDArray
            Predicted labels.
        soft_labels : npt.NDArray, optional
            Soft class labels, returned when `return_soft` is True.

        Prediction options follow the VGL model; `return_soft` also returns
        the soft class labels.
        """
        assert self.em is not None, "`fit` must be called before `predict`"

        T = self._default_T if T is None else T

        label_size = label_size or np.count_nonzero(label_train + 1)
        K = K or label_train.max() + 1

        if self._cppVGL is None:
            self._init_cpp(K, min_edge_weight)

            self.measure("time_hot_posterior", self._hot_posterior, T)
            self.measure("time_W", self._compute_W)
            self.measure("time_L", self._compute_L)

            self.nnz["nnz_Z"] = self.em.q.nnz
            self.nnz["nnz_L"] = self._cppVGL.L.nnz

        self.measure(
            "time_A",
            self._compute_soft_class_matrix,
            label_train=label_train,
            label_size=label_size,
            gamma=gamma,
            cg_rtol=cg_rtol,
            cg_maxiter=cg_maxiter,
        )
        predicted_labels, soft_labels = self.measure(
            "time_predict",
            self._predict_transductive,
            label_train=label_train,
            K=K,
            class_norm=class_norm,
        )
        return (predicted_labels, soft_labels) if return_soft else predicted_labels

    def predict_inductive(
        self,
        X: npt.NDArray,
        T: float | None = None,
        class_norm: bool = True,
        batch_size: int | None = None,
        return_soft: bool = False,
        device="cpu",
    ):
        """
        Run inductive VGL prediction while recording timings.

        Parameters
        ----------
        X : npt.NDArray
            Unseen input data.
        T : float, optional
            Temperature.
        class_norm : bool, optional
            Whether to normalize class scores.
        batch_size : int, optional
            Number of samples processed per inference batch.
        return_soft : bool, optional
            Whether to also return soft class labels.
        device : str, optional
            Device used by the inference model.

        Returns
        -------
        predicted_labels : npt.NDArray
            Predicted labels.
        soft_labels : npt.NDArray, optional
            Soft class labels, returned when `return_soft` is True.

        Prediction options follow the VGL model; `return_soft` also returns
        the soft class labels.
        """
        assert (
            self._cppVGL.soft_class_matrix is not None
        ), "The soft_class_matrix must be first created"
        T = self._default_T if T is None else T
        K = self._cppVGL.soft_class_matrix.shape[1]

        if self.Z_test is None:
            self.Z_test = self.measure(
                "time_Z",
                self._compute_Z,
                X,
                T=T,
                batch_size=batch_size,
                device=device,
            )
        predicted_labels, soft_labels = self.measure(
            "time_predict_test",
            self._predict_inductive,
            self.Z_test,
            K,
            class_norm=class_norm,
        )
        return (predicted_labels, soft_labels) if return_soft else predicted_labels


class vMFAGLProfiler(VGLProfiler, vMFAGL):
    def __init__(self, *args, **kwargs):
        vMFAGL.__init__(self, *args, **kwargs)
        VGLProfiler.__init__(self)


class vGMMGLProfiler(VGLProfiler, vGMMGL):
    def __init__(self, *args, **kwargs):
        vGMMGL.__init__(self, *args, **kwargs)
        VGLProfiler.__init__(self)
