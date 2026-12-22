"""Forecast cell-centroid displacement from seven consecutive body and nucleus observations."""

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge


def length(v):
    return np.linalg.norm(v, axis=-1)


def geometry(x, condition):
    x = np.asarray(x, float)
    if x.ndim != 3 or x.shape[1:] != (7, 10) or not np.isfinite(x).all():
        raise ValueError(
            "Require seven finite rows with ten measured geometry variables"
        )
    body, nuc = x[:, :, :2], x[:, :, 2:4]
    previous = body[:, -1] - body[:, 0]
    offset = body - nuc
    # Retain short, medium and older velocities separately to estimate localization noise.
    vectors = []
    for series in (body, nuc):
        vectors.extend(
            [
                series[:, -1] - series[:, -2],
                (series[:, -1] - series[:, -4]) / 3,
                (series[:, -4] - series[:, 0]) / 3,
                (series[:, -1] - series[:, 0]) / 6,
                series[:, -2] - series[:, -3],
                series[:, -3] - series[:, -4],
            ]
        )
    vectors.extend([offset[:, -1], offset[:, -3:].mean(1), offset.mean(1)])
    vectors = np.stack(vectors, axis=1)

    # The unsigned alignment is a scalar under any reversal/rotation of camera axes.
    def cosine(a, b):
        return (a * b).sum(1) / np.maximum(0.25, length(a) * length(b))

    def persistence(series):
        return length(series[:, -1] - series[:, 0]) / np.maximum(
            0.25, length(np.diff(series, axis=1)).sum(1)
        )

    scalars = [
        np.asarray(condition, float),
        persistence(body),
        persistence(nuc),
        cosine(previous, offset[:, -1]),
        cosine(vectors[:, 1], vectors[:, 2]),
        cosine(vectors[:, 1], vectors[:, 7]),
        length(offset[:, -1]),
        length(offset[:, -1] - offset[:, 0]),
        length(previous) / 6,
        length(np.diff(body, axis=1)).mean(1),
        length(np.diff(nuc, axis=1)).mean(1),
    ]
    shapes = x[:, :, 4:]
    scalars.extend(shapes[:, -1].T)
    scalars.extend((shapes[:, -1] - shapes[:, 0]).T)
    scalars.extend(shapes.mean(1).T)
    scalar = np.stack(scalars, axis=1)
    # A local coordinate frame lets tree competitors also share statistical strength across rotations.
    axis = np.where((length(previous) > 0.3)[:, None], previous, offset[:, -1])
    axis = np.where((length(axis) > 1e-10)[:, None], axis, np.array([1.0, 0.0]))
    axis = axis / length(axis)[:, None]
    basis = np.stack([axis, np.stack([-axis[:, 1], axis[:, 0]], axis=1)], axis=1)
    projected = np.einsum("ndc,nvc->nvd", basis, vectors)
    return vectors, scalar, basis, np.c_[projected.reshape(len(x), -1), scalar]


def scaling(train):
    median = np.median(train, axis=0)
    return median, np.maximum(
        1e-4, np.quantile(train, 0.8, axis=0) - np.quantile(train, 0.2, axis=0)
    )


def fit_vector(
    train, test, weights, y, regularization, robust, capture=None, label=None
):
    # Standardize each vector by a single scalar to preserve rotational symmetry.
    scale = np.sqrt(np.average((train * train).sum(2), axis=0, weights=weights)).clip(
        0.15
    )
    xx = train.transpose(0, 2, 1) / scale
    xt = test.transpose(0, 2, 1) / scale
    coef = np.zeros(train.shape[1])
    for step in range(4 if robust else 1):
        err = length((xx @ coef) - y)
        # Iteratively reweighted ridge approximates expected Euclidean displacement error.
        w = weights / np.maximum(err, 1.25) if step else weights
        w = w / w.mean()
        zz = xx.reshape(-1, xx.shape[-1])
        ww = np.repeat(w, 2)
        coef = np.linalg.solve(
            (zz.T * ww) @ zz + regularization * np.eye(zz.shape[1]),
            (zz.T * ww) @ y.reshape(-1),
        )
    if capture is not None:
        capture[label] = coef / scale
    return xt @ coef


def basis_terms(v, s, mask):
    # Weight a short list of directions, including body–nucleus spring and past propulsion,
    # by the cell's state. Extra lag directions enter as ordinary, unmodulated terms.
    chosen = v[:, [0, 1, 2, 6, 7, 8, 12, 13], :]
    s = s[:, mask]
    return np.concatenate(
        [v, (chosen[:, :, None, :] * s[:, None, :, None]).reshape(len(v), -1, 2)],
        axis=1,
    )


def kalman(x, ratio):
    # One-dimensional covariance is shared by the independent camera axes.
    f = np.array([[1.0, 1.0], [0.0, 1.0]])
    pos = x[:, 0, :2].copy()
    speed = np.zeros_like(pos)
    cov = np.diag([1.0, 4.0])
    noise = ratio * np.array([[0.25, 0.5], [0.5, 1.0]])
    for j in range(1, 7):
        pos += speed
        cov = f @ cov @ f.T + noise
        gain = cov[:, 0] / (cov[0, 0] + 1)
        innovation = x[:, j, :2] - pos
        pos += gain[0] * innovation
        speed += gain[1] * innovation
        cov = cov - np.outer(gain, cov[0])
    return pos + 3 * speed - x[:, -1, :2]


def methods(x, y, w, condition, xt, ct, capture=None):
    v, s, basis, features = geometry(x, condition)
    vt, st, bt, features_t = geometry(xt, ct)
    center, scale = scaling(s)
    if capture is not None:
        capture.update(center=center, scale=scale)
    s = np.tanh((s - center) / scale)
    st = np.tanh((st - center) / scale)
    pred = {
        "stationary": np.zeros((len(xt), 2)),
        "last_velocity": 3 * vt[:, 0],
        "last15_velocity": 3 * vt[:, 1],
        "mean_velocity": 3 * vt[:, 3],
        "damped_velocity": 1.5 * vt[:, 1],
        "nuclear_velocity": 3 * vt[:, 7],
    }
    for ratio in (0.03, 0.3, 3.0):
        pred[f"kalman_{ratio}"] = kalman(xt, ratio)
    for decay in (0.3, 0.6, 0.85):
        steps = np.diff(xt[:, :, :2], axis=1)
        weights = decay ** np.arange(5, -1, -1)
        pred[f"persistent_walk_{decay}"] = np.average(
            steps, axis=1, weights=weights
        ) * (decay + decay**2 + decay**3)
    coord = np.einsum("ndc,nc->nd", basis, y)
    for penalty in (10.0, 100.0):
        pred[f"equivariant_ridge_{penalty}"] = fit_vector(
            v, vt, w, y, penalty, False, capture, f"equivariant_ridge_{penalty}"
        )
        ridge = Ridge(alpha=penalty).fit(
            np.c_[v.reshape(len(v), -1), s], y, sample_weight=w
        )
        if capture is not None:
            capture[f"camera_ridge_{penalty}"] = (ridge.coef_, ridge.intercept_)
        pred[f"camera_ridge_{penalty}"] = ridge.predict(
            np.c_[vt.reshape(len(vt), -1), st]
        )
    pred["robust_linear"] = fit_vector(v, vt, w, y, 50.0, True)
    # Fit nonlinear off-the-shelf comparisons on all the same raw information.
    for leaf in (16, 64):
        tree = ExtraTreesRegressor(
            n_estimators=96,
            min_samples_leaf=leaf,
            max_features=0.8,
            n_jobs=2,
            random_state=2437,
        )
        tree.fit(features, coord, sample_weight=w)
        if capture is not None:
            capture[f"extra_trees_{leaf}"] = tree
        pred[f"extra_trees_{leaf}"] = np.einsum(
            "nd,ndc->nc", tree.predict(features_t), bt
        )
    estimates = []
    for k in (0, 1):
        boosted = HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=32,
            l2_regularization=4,
            early_stopping=False,
            random_state=242,
        )
        estimates.append(
            boosted.fit(features, coord[:, k], sample_weight=w).predict(features_t)
        )
        if capture is not None:
            capture[f"boosted_axis_{k}"] = boosted
    pred["boosting"] = np.einsum("nd,ndc->nc", np.stack(estimates, axis=1), bt)
    for name, mask in {"all": np.arange(s.shape[1]), "motion": np.arange(11)}.items():
        a = basis_terms(v, s, mask)
        b = basis_terms(vt, st, mask)
        for pen in (30.0, 300.0, 1500.0):
            pred[f"coupled_{name}_{pen}"] = fit_vector(
                a, b, w, y, pen, True, capture, f"coupled_{name}_{pen}"
            )
    pred["no_nucleus"] = fit_vector(v[:, :6], vt[:, :6], w, y, 50.0, True)
    return pred
