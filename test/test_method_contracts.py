import importlib
import inspect

import numpy as np
import pytest

from gssl.utils.sanity import check_labels


def _fit_arguments(case):
    fit_names = {"eps", "limit", "rng", "verbose", "C_prime", "G", "E"}
    return {
        name: value
        for name, value in case.fit_predict_kwargs.items()
        if name in fit_names
    }


def _assert_prediction_contract(result, X, labels):
    assert isinstance(result, tuple)
    assert len(result) == 2
    predictions, scores = result
    K = int(labels.max()) + 1

    assert isinstance(predictions, np.ndarray)
    assert predictions.shape == (len(X),)
    assert np.issubdtype(predictions.dtype, np.integer)
    assert np.all((0 <= predictions) & (predictions < K))

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (len(X), K)
    assert np.issubdtype(scores.dtype, np.floating)
    assert np.isfinite(scores).all()

    labeled = labels != -1
    np.testing.assert_array_equal(predictions[labeled], labels[labeled])
    unlabeled = ~labeled
    np.testing.assert_array_equal(
        predictions[unlabeled], np.argmax(scores[unlabeled], axis=1)
    )


def test_common_prediction_api(parametrized_method_case):
    model = parametrized_method_case.factory()
    predict_parameters = inspect.signature(model.predict).parameters
    fit_predict_parameters = inspect.signature(model.fit_predict).parameters

    assert {"label_train", "return_soft"} <= set(predict_parameters)
    assert {"X", "label_train", "return_soft"} <= set(fit_predict_parameters)


def test_fit_predict_outputs_and_edge_cases(parametrized_method_case, method_data):
    case = parametrized_method_case
    X, labels = method_data
    model = case.factory()
    result = model.fit_predict(
        X=X,
        label_train=labels,
        **case.fit_predict_kwargs,
    )

    _assert_prediction_contract(result, X, labels)

    predictions_only = model.predict(
        label_train=labels,
        **case.predict_kwargs,
    )
    assert isinstance(predictions_only, np.ndarray)
    assert predictions_only.shape == (len(X),)

    all_labeled = np.tile(np.array([0, 1], dtype=np.int64), len(X) // 2)
    labeled_result = model.predict(
        label_train=all_labeled,
        return_soft=True,
        **case.predict_kwargs,
    )
    _assert_prediction_contract(labeled_result, X, all_labeled)

    if case.rejects_label_mismatch:
        with pytest.raises(ValueError):
            model.predict(
                label_train=labels[:-1],
                return_soft=True,
                **case.predict_kwargs,
            )
    else:
        invalid_options = dict(case.fit_predict_kwargs)
        invalid_options["G"] = 6
        with pytest.raises(ValueError, match="G <= C"):
            case.factory().fit_predict(
                X=X,
                label_train=labels,
                **invalid_options,
            )


def test_fit_predict_matches_explicit_fit_and_predict(
    parametrized_method_case, method_data
):
    case = parametrized_method_case
    X, labels = method_data
    fit_kwargs = _fit_arguments(case)

    explicit = case.factory()
    explicit.fit(X=X, **fit_kwargs)
    expected = explicit.predict(
        label_train=labels,
        return_soft=True,
        **case.predict_kwargs,
    )

    combined = case.factory()
    actual = combined.fit_predict(
        X=X,
        label_train=labels,
        **case.fit_predict_kwargs,
    )

    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_allclose(actual[1], expected[1], rtol=1e-6, atol=1e-8)


def test_rejects_labels_below_unlabeled_sentinel(parametrized_method_case, method_data):
    case = parametrized_method_case
    X, labels = method_data
    model = case.factory()
    fit_kwargs = _fit_arguments(case)
    model.fit(X=X, **fit_kwargs)

    invalid_labels = labels.copy()
    invalid_labels[1] = -2

    with pytest.raises(
        ValueError, match="label_train values must be -1 or non-negative"
    ):
        model.predict(
            label_train=invalid_labels,
            return_soft=True,
            **case.predict_kwargs,
        )


@pytest.mark.parametrize(
    ("labels", "kwargs", "exception"),
    [
        (np.array([[0], [-1]]), {}, ValueError),
        (np.array([0.0, -1.0]), {}, TypeError),
        (np.array([True, False]), {}, TypeError),
        (np.array([0, -2]), {}, ValueError),
        (np.array([0, 1]), {"N": 3}, ValueError),
        (np.array([0, 2]), {"K": 2}, ValueError),
        (np.array([0, 0]), {"K": True}, ValueError),
        (np.array([0, -1]), {"K": 0}, ValueError),
        (np.array([-1, -1]), {}, ValueError),
        (np.array([np.iinfo(np.uint64).max, 0], dtype=np.uint64), {"N": 2}, ValueError),
    ],
    ids=[
        "two-dimensional",
        "floating-point",
        "boolean",
        "below-sentinel",
        "length-mismatch",
        "K-below-observed-class",
        "boolean-K",
        "zero-K",
        "all-unlabeled",
        "int64-overflow",
    ],
)
def test_check_labels_rejects_invalid_label_contracts(labels, kwargs, exception):
    with pytest.raises(exception):
        check_labels(labels, **kwargs)


def test_check_labels_accepts_torch_tensor_and_returns_int64():
    import torch

    labels, label_size, K = check_labels(
        torch.tensor([0, -1, 1], dtype=torch.int64),
        N=3,
    )

    np.testing.assert_array_equal(labels, np.array([0, -1, 1], dtype=np.int64))
    assert labels.dtype == np.int64
    assert label_size == 2
    assert K == 2


def test_model_fit_runs_input_validation(
    parametrized_method_case, method_data, monkeypatch
):
    case = parametrized_method_case
    X, _ = method_data
    validated_by = []

    for module_name in (
        "gssl.utils.kmeans",
        "emmi.em.EM",
        "vamm.em.Variational",
    ):
        module = importlib.import_module(module_name)
        original_check_array = module.check_array

        def tracked_check_array(
            *args,
            _check_array=original_check_array,
            _module_name=module_name,
            **kwargs,
        ):
            if kwargs.get("name") == "X":
                validated_by.append(_module_name)
            return _check_array(*args, **kwargs)

        monkeypatch.setattr(module, "check_array", tracked_check_array)

    model = case.factory()
    model.fit(X=X, **_fit_arguments(case))

    assert validated_by, f"{case.name} fit did not validate its input"
