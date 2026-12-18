# Copyright (C) 2024 Machine Learning Lab of the University of Oldenburg.
# Licensed under the Academic Free License version 3.0

import zipfile
import numpy as np
import pandas as pd

from gssl import AGR, EAGR, fFME, rFME, MiMoLaP, DDGL, MFAGL, vGMMGL, vMFAGL, vMFAGLens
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
    "vmfaglens": vMFAGLens,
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
    "vmfaglens": "v-MFA-GL-ens",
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


def compute_topk_accuracy(soft_labels, gt_labels, k=5):
    topk = np.argpartition(soft_labels, -k, axis=1)[:, -k:]
    return (topk == gt_labels[:, None]).any(axis=1).mean()


def run(model_name, dataset, labels, label_train, C, rng):
    N, D = dataset["train"]["X"].shape

    model = algorithms[model_name](C, D)
    kwargs = (
        dict(mode=model_name[7:]) if model_name in ("mimolaplg", "mimolaph") else {}
    )
    kwargs |= dict(use_testset=True) if model_name in ("ffme", "rfme") else {}

    predict_inductive = hasattr(model, "predict_inductive")

    predicted_labels, soft_labels = model.fit_predict(
        dataset["train"]["X"],
        label_train,
        rng=rng,
        return_soft=True,
        **kwargs,
    )
    if predict_inductive:
        predicted_labels_test, soft_labels_test = model.predict_inductive(
            dataset["test"]["X"],
            return_soft=True,
        )

    k = 5
    acc = np.mean(
        predicted_labels[label_train == -1] == dataset["train"]["y"][label_train == -1]
    )
    topk_acc = compute_topk_accuracy(soft_labels, dataset["train"]["y"], k=k)
    print(
        f"{names[model_name]} (Letter): Top-1 Error {(1-acc)*100:.2f}%, Top-{k} Error {(1-topk_acc)*100:.2f}%"
    )
    if predict_inductive:
        acc_test = np.mean(predicted_labels_test == dataset["test"]["y"])
        topk_acc_test = compute_topk_accuracy(
            soft_labels_test, dataset["test"]["y"], k=k
        )
        print(
            f"{names[model_name]} (Letter): Top-1 Test Error {(1-acc_test)*100:.2f}%, Top-{k} Test Error {(1-topk_acc_test)*100:.2f}%"
        )


if __name__ == "__main__":
    models = [
        "agr",
        "eagr",
        "ffme",
        "rfme",
        "mimolaplg",
        "mimolaph",
        "ddgl",
        # "mfagl",
        "vgmmgl",
        "vmfagl",
        "vmfaglens",
    ]
    C = 1000  # number of components/clusters
    Nl = 26  # number of labeled data points

    seed = 100  # for random number generation

    rng = np.random.default_rng(seed)

    data, labels = read_data()

    dataset = {
        "train": {"X": data[:-4000], "y": labels[:-4000]},
        "test": {"X": data[-4000:], "y": labels[-4000:]},
    }
    label_names = np.unique(labels)
    label_train = draw_labels(
        dataset["train"]["y"], label_names, Nl, even_labels=True, rng=rng
    )

    for model_name in models:
        run(model_name, dataset, labels, label_train, C, seed)
