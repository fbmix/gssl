# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

import zipfile
import numpy as np
import pandas as pd

from gssl import AGR, EAGR, fFME, rFME, MiMoLaP, vGMMGL, vMFAGL
from gssl.algorithms.ddglwrapper import DDGL
from gssl.algorithms.mfaglwrapper import MFAGL
from gssl.utils.profiler import (
    AGRProfiler,
    EAGRProfiler,
    fFMEProfiler,
    rFMEProfiler,
    MiMoLaPProfiler,
    DDGLwrapperProfiler,
    MFAGLwrapperProfiler,
    vGMMGLProfiler,
    vMFAGLProfiler,
)

from utils import draw_labels

algorithms = {
    "agr": AGR,
    "eagr": EAGR,
    "ffme": fFME,
    "rfme": rFME,
    "mimolaplg": MiMoLaP,
    "mimolaph": MiMoLaP,
    "ddgl": DDGL,
    "mfagl": MFAGL,
    "vgmmgl": vGMMGL,
    "vmfagl": vMFAGL,
}

profilers = {
    "agr": AGRProfiler,
    "eagr": EAGRProfiler,
    "ffme": fFMEProfiler,
    "rfme": rFMEProfiler,
    "mimolaplg": MiMoLaPProfiler,
    "mimolaph": MiMoLaPProfiler,
    "ddgl": DDGLwrapperProfiler,
    "mfagl": MFAGLwrapperProfiler,
    "vgmmgl": vGMMGLProfiler,
    "vmfagl": vMFAGLProfiler,
}

names = {
    "agr": "AGR",
    "eagr": "EAGR",
    "ffme": "f-FME",
    "rfme": "r-FME",
    "mimolaplg": "MiMoLaPᴸᴳ",
    "mimolaph": "MiMoLaPᴴ",
    "ddgl": "DDGL",
    "mfagl": "MFA-GL",
    "vgmmgl": "v-GMMᵈ-GL",
    "vmfagl": "v-MFA-GL",
}


def read_data():
    zf = zipfile.ZipFile("./data/letter+recognition.zip")
    letter = pd.read_csv(
        zf.open("letter-recognition.data"),
        header=None,
    )
    labels = letter[0].to_numpy()
    labels_grouped = np.argwhere(labels == np.unique(labels)[:, np.newaxis])
    labels_rel = labels_grouped[np.argsort(labels_grouped[:, 1]), 0]
    data = letter.drop(columns=[letter.columns[0]]).to_numpy()
    data = np.ascontiguousarray(data, dtype=np.float64)
    return data, labels_rel


def run(model_name, dataset, labels, label_train, C, rng):
    X = dataset["train"]["X"]
    N, D = X.shape

    model = algorithms[model_name](C, D)
    profiler = profilers[model_name](C, D)

    kwargs = (
        dict(mode=model_name[7:]) if model_name in ("mimolaplg", "mimolaph") else {}
    )
    model.fit(X, rng=rng)
    profiler.fit(X, rng=rng)

    predicted_labels_profiler = profiler.predict(
        X, label_train, **kwargs
    )  # threshold="1/C"
    predicted_labels = model.predict(X, label_train, **kwargs)
    assert (predicted_labels == predicted_labels_profiler).all()

    if hasattr(model, "predict_inductive"):
        predicted_labels_test, soft_labels_test = model.predict_inductive(
            dataset["test"]["X"],
            return_soft=True,
        )
        predicted_labels_profiler_test, soft_labels_profiler_test = (
            profiler.predict_inductive(
                dataset["test"]["X"],
                return_soft=True,
            )
        )
        assert (predicted_labels_test == predicted_labels_profiler_test).all()

    print(profiler.time)
    print(profiler.nnz)

    acc = np.mean(
        predicted_labels[label_train == -1] == dataset["train"]["y"][label_train == -1]
    )
    print(f"Error-Rate of {names[model_name]} on Letter is {(1 - acc) * 100:.2f}%")


if __name__ == "__main__":
    models = [
        "agr",
        "eagr",
        "ffme",
        "rfme",
        "mimolaplg",
        "mimolaph",
        "ddgl",
        "mfagl",
        "vgmmgl",
        "vmfagl",
    ]
    C = 500  # number of components/clusters
    Nl = 100  # number of labeled data points

    seed = 100  # for random number generation

    rng = np.random.default_rng(seed)

    data, labels = read_data()

    dataset = {"train": {}, "test": {}}

    dataset["train"]["X"] = data[:-4000]
    dataset["test"]["X"] = data[-4000:]

    dataset["train"]["y"] = labels[:-4000]
    dataset["test"]["y"] = labels[-4000:]

    label_names = np.unique(labels)
    label_train = draw_labels(
        dataset["train"]["y"], label_names, Nl, even_labels=True, rng=rng
    )

    for model_name in models:
        run(model_name, dataset, labels, label_train, C, seed)
