import numpy as np


def fit_anchor_model(model_class, anchors, X):
    model = model_class(C=len(anchors), init_means=anchors.copy())
    model.fit(X, rng=17)
    assert model.anchor.shape == anchors.shape
    return model


def nearest_anchor_membership(X, anchors):
    squared_distances = np.sum(
        (X[:, None, :] - anchors[None, :, :]) ** 2, axis=2
    )
    nearest = np.argmin(squared_distances, axis=1)
    return np.eye(len(anchors), dtype=np.float64)[nearest]


def assert_single_neighbor_embedding(
    model_class, anchors, X, labels, prediction_options
):
    model = fit_anchor_model(model_class, anchors, X)
    model.predict(labels, return_soft=True, **prediction_options)

    expected = nearest_anchor_membership(X, model.anchor)
    actual = model.Z.toarray()
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
    assert np.count_nonzero(actual) == len(X)
    np.testing.assert_allclose(actual.sum(axis=1), np.ones(len(X)))


def flae_reference(X, anchors, neighbor_count, beta):
    squared_distances = np.sum(
        (X[:, None, :] - anchors[None, :, :]) ** 2, axis=2
    )
    nearest = np.argsort(squared_distances, axis=1)[:, :neighbor_count]
    weights = np.empty((len(X), neighbor_count), dtype=np.float64)

    for row, neighbors in enumerate(nearest):
        offsets = anchors[neighbors] - X[row]
        covariance = offsets @ offsets.T
        diagonal = np.exp(np.diag(covariance) / np.max(np.diag(covariance)))
        diagonal /= diagonal.sum()
        covariance += beta * np.diag(diagonal)
        covariance += 1e-4 * np.eye(neighbor_count)
        row_weights = np.linalg.solve(covariance, np.ones(neighbor_count))
        row_weights = np.abs(row_weights)
        weights[row] = row_weights / row_weights.sum()

    return nearest, weights


def indicator(labels, K):
    result = np.zeros((len(labels), K), dtype=np.float64)
    known = labels != -1
    result[np.flatnonzero(known), labels[known]] = 1.0
    return result


def ffme_primal_reference(X, Z, labels, *, ul, uu, mu, gamma):
    n, dimension = X.shape
    K = int(labels.max()) + 1
    Y = indicator(labels, K)
    labeled = labels != -1

    X_centered = X - X.mean(axis=0, keepdims=True)
    feature_gram = X_centered.T @ X_centered + gamma * np.eye(dimension)
    row_weights = np.where(labeled, ul, uu)
    U = np.diag(row_weights)
    V = np.diag(row_weights + mu + 1.0)

    anchor_mass = Z.sum(axis=0)
    inverse_penalty = np.zeros((Z.shape[1] + 1 + dimension,) * 2)
    inverse_penalty[: Z.shape[1], : Z.shape[1]] = np.diag(anchor_mass)
    inverse_penalty[Z.shape[1], Z.shape[1]] = n / mu
    inverse_penalty[-dimension:, -dimension:] = feature_gram / mu
    penalty = np.linalg.inv(inverse_penalty)

    design = np.column_stack((Z, np.ones(n), X_centered))
    return np.linalg.solve(V - design @ penalty @ design.T, U @ Y)


def rfme_anchor_reference(anchors, Z, labels, *, ul, uu, mu, gamma):
    K = int(labels.max()) + 1
    Y = indicator(labels, K)
    labeled = labels != -1

    W_graph = Z.T @ Z
    degree = W_graph.sum(axis=1)
    inverse_sqrt_degree = np.divide(
        1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0
    )
    D = np.diag(inverse_sqrt_degree)
    L = np.eye(W_graph.shape[0]) - D @ W_graph @ D

    anchor_rows = anchors.T
    centered_anchors = anchor_rows - anchor_rows.mean(axis=1, keepdims=True)
    projection = np.linalg.solve(
        centered_anchors @ centered_anchors.T
        + gamma * np.eye(centered_anchors.shape[0]),
        centered_anchors,
    )
    row_weights = np.where(labeled, ul, uu)
    U = np.diag(row_weights)
    component_count = anchors.shape[0]
    centered_penalty = (mu / component_count) * np.ones(
        (component_count, component_count)
    )
    system = (
        L
        + Z.T @ U @ Z
        + mu * np.eye(component_count)
        - centered_penalty
        - mu * centered_anchors.T @ projection
    )
    component_scores = np.linalg.solve(system, Z.T @ U @ Y)
    return Z @ component_scores


def labels_on_distinct_components(posterior):
    assignments = posterior.argmax(axis=1)
    selected = []
    for component in np.unique(assignments):
        candidates = np.flatnonzero(assignments == component)
        selected.append(candidates[np.argmax(posterior[candidates, component])])
        if len(selected) == 2:
            break
    assert len(selected) == 2
    labels = np.full(len(posterior), -1, dtype=np.int64)
    labels[selected] = [0, 1]
    return labels, np.asarray(selected)


def mimolap_reference(model, posterior, labels, selected, mode, gamma):
    Y = indicator(labels, 2)
    Y_tilde = posterior[selected].T @ Y[selected]
    component_count = posterior.shape[1]

    if mode == "lg":
        transition = model.S.detach().cpu().numpy()
        system = np.eye(component_count) - transition / (1 + gamma)
        system += 1e-6 * np.eye(component_count)
        component_scores = np.linalg.solve(system, Y_tilde)
    else:
        laplacian = model.L.detach().cpu().numpy()
        labeled_components = posterior[selected].argmax(axis=1)
        unlabeled_components = np.setdiff1d(
            np.arange(component_count), labeled_components
        )
        component_scores = np.zeros((component_count, 2))
        component_scores[labeled_components] = Y_tilde[labeled_components]
        if len(unlabeled_components):
            Lnn = laplacian[np.ix_(unlabeled_components, unlabeled_components)]
            Lnm = laplacian[np.ix_(unlabeled_components, labeled_components)]
            Lnn += 1e-6 * np.eye(len(unlabeled_components))
            component_scores[unlabeled_components] = -np.linalg.solve(
                Lnn, Lnm @ Y_tilde[labeled_components]
            )

    return posterior @ component_scores


def dense_mixture_reference(model, labels, gamma, class_norm):
    Z = model.Z.detach().cpu().numpy()
    L = model.L.detach().cpu().numpy()
    labeled = np.flatnonzero(labels != -1)
    Z_labeled = Z[labeled]
    Y = indicator(labels, int(labels.max()) + 1)[labeled]
    system = Z_labeled.T @ Z_labeled + gamma * L + 1e-6 * np.eye(Z.shape[1])
    class_matrix = np.linalg.solve(system, Z_labeled.T @ Y)
    scores = Z @ class_matrix
    if class_norm:
        scores /= scores.sum(axis=0, keepdims=True)
    return scores


def threshold_embedding(posterior, threshold):
    resolved = 1 / posterior.shape[1] if threshold == "1/C" else threshold
    return np.where(posterior > resolved, posterior, 0.0)


def topk_embedding(posterior, count):
    nearest = np.argsort(posterior, axis=1)[:, -count:]
    result = np.zeros_like(posterior)
    rows = np.arange(len(posterior))[:, None]
    selected = posterior[rows, nearest]
    selected /= selected.sum(axis=1, keepdims=True)
    result[rows, nearest] = selected
    return result


def dense_wrapper_prediction_reference(model, labels, gamma, class_norm):
    Z = model.Z.toarray()
    L = model.L.toarray()
    labeled = np.flatnonzero(labels != -1)
    Y = indicator(labels[labeled], int(labels.max()) + 1)
    Z_labeled = Z[labeled]
    system = Z_labeled.T @ Z_labeled + gamma * L + 1e-6 * np.eye(Z.shape[1])
    class_matrix = np.linalg.solve(system, Z_labeled.T @ Y)
    scores = Z @ class_matrix
    if class_norm:
        scores /= scores.sum(axis=0, keepdims=True)
    predictions = scores.argmax(axis=1)
    predictions[labels != -1] = labels[labels != -1]
    return predictions, scores


def assert_sparse_wrapper_prediction(
    model_class,
    constructor_options,
    X,
    labels,
    threshold,
    embedding_kind,
    class_norm,
    class_norm_supported,
):
    from scipy import sparse

    model = model_class(C=3, D=3, **constructor_options)
    model.fit(X, eps=1e-3, limit=10, rng=815, verbose=False)
    gamma = 0.75
    predict_options = {"class_norm": class_norm} if class_norm_supported else {}
    predictions, scores = model.predict(
        labels,
        gamma=gamma,
        threshold=threshold,
        return_soft=True,
        **predict_options,
    )

    assert model._GL is model._GLsparse
    assert sparse.isspmatrix_csr(model.Z)
    posterior = model.em.pjc.detach().cpu().numpy()
    if embedding_kind == "threshold":
        expected_embedding = threshold_embedding(posterior, threshold)
    else:
        expected_embedding = topk_embedding(posterior, threshold)
    np.testing.assert_allclose(
        model.Z.toarray(), expected_embedding, rtol=1e-10, atol=1e-12
    )

    expected_predictions, expected_scores = dense_wrapper_prediction_reference(
        model, labels, gamma, class_norm
    )
    np.testing.assert_allclose(scores, expected_scores, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(predictions, expected_predictions)
    assert scores.shape == (len(X), 2)
    assert np.isfinite(scores).all()


def vgl_class_matrix_reference(model, X, labels):
    model.compute_soft_class_matrix(
        labels,
        K=2,
        gamma=0.9,
        cg_rtol=1e-12,
        cg_maxiter=100,
    )
    actual = model._cppVGL.soft_class_matrix
    system = model._cppVGL.W_l.toarray()
    right_hand_side = model._cppVGL.B.toarray()
    expected = np.linalg.solve(system, right_hand_side)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-9)


def vgl_inductive_reference(model, X_test, X_train, labels):
    model.compute_soft_class_matrix(
        labels, K=2, cg_rtol=1e-12, cg_maxiter=100
    )
    predictions, scores = model.predict_inductive(
        X_test, class_norm=False, return_soft=True
    )
    weights, indices = model.inference_model.topk_posterior(
        X=X_test,
        k=model.em.C_prime,
        beta=1 / model._default_T,
        verbose=False,
    )
    component_scores = model._cppVGL.soft_class_matrix
    active = np.asarray(model.mask, dtype=bool)
    active_index = np.full(model.C, -1, dtype=int)
    active_index[active] = np.arange(np.count_nonzero(active))
    expected_scores = np.zeros((len(X_test), 2), dtype=np.float64)
    for row in range(len(X_test)):
        for weight, component in zip(
            weights[row].cpu().numpy(), indices[row].cpu().numpy()
        ):
            if active[component]:
                expected_scores[row] += (
                    weight * component_scores[active_index[component]]
                )

    np.testing.assert_allclose(scores, expected_scores, rtol=1e-7, atol=1e-9)
    np.testing.assert_array_equal(predictions, expected_scores.argmax(axis=1))
    assert scores.shape == (len(X_test), 2)
