"""Cross-fit CCA, covariance alignment, reduced-rank ridge, and nonlinear calibration on paired chemicals."""

import hashlib
import io
import json
import sys
import warnings
import numpy as np
from scipy import linalg
from scipy.spatial.distance import cdist
from repeat_painting import (
    standard,
    diag_fit,
    apply_diag,
    robust_change,
    mixed,
    combine,
)


def fold_roles(ids):
    if len(set(ids)) != len(ids):
        raise ValueError("Anchor compounds must have unique identifiers")
    order = sorted(
        range(len(ids)),
        key=lambda i: hashlib.sha256(("alignment-v1/" + str(ids[i])).encode()).digest(),
    )
    roles = np.empty(len(ids), int)
    roles[order] = np.arange(len(ids)) % 5
    return roles


def covariance(x, reg):
    s = x.T @ x / max(len(x) - 1, 1)
    s = s + reg * max(s.trace() / len(s), 1e-8) * np.eye(len(s))
    v, u = linalg.eigh(s)
    v = np.maximum(v, 1e-10)
    right = (u * np.sqrt(v)) @ u.T
    inv = (u / np.sqrt(v)) @ u.T
    return right, inv


def paired_linear(x, y, test, reg, ranks):
    xm = x.mean(0)
    ym = y.mean(0)
    X = x - xm
    Y = y - ym
    T = test - xm
    _, a = covariance(X, reg)
    b, ib = covariance(Y, reg)
    cross = X.T @ Y / (len(x) - 1)
    # Mukherjee–Zhu reduced-rank ridge projects the ridge solution onto
    # eigenvectors of Y' X (X'X + lambda I)^-1 X' Y, including its penalty.
    coef = a @ a @ cross
    _, vec = linalg.eigh(cross.T @ coef)
    vec = vec[:, ::-1]
    U, S, Vt = linalg.svd(a @ cross @ ib, full_matrices=False)
    direct = T @ coef
    pred = {"ridge": ym + direct}
    for r in ranks:
        v = vec[:, :r]
        pred[f"rrr_{r}"] = ym + (direct @ v) @ v.T
        pred[f"cca_{r}"] = ym + (T @ a @ U[:, :r] * S[:r]) @ Vt[:r] @ b
    return pred


def coral(x, y, test, reg):
    xm = x.mean(0)
    ym = y.mean(0)
    X = x - xm
    Y = y - ym
    _, ax = covariance(X, reg)
    by, ay = covariance(Y, reg)
    tx = (test - xm) @ ax
    # CORAL matches the covariance without using anchor pairing. The paired
    # Procrustes control also orients the two whitened axes by matched identity.
    U, _, Vt = linalg.svd((X @ ax).T @ (Y @ ay), full_matrices=False)
    return {"coral": ym + tx @ by, "paired": ym + tx @ (U @ Vt) @ by}


def kernel_design(x, test, kind, width):
    rng = np.random.default_rng(41391)
    ix = (
        rng.choice(len(x), size=min(192, len(x)), replace=False)
        if len(x) > 192
        else np.arange(len(x))
    )
    landmark = x[ix]
    metric = "sqeuclidean" if kind == "rbf" else "cityblock"
    dist = cdist(landmark, landmark, metric=metric)
    positive = dist[dist > 0]
    den = max(float(np.median(positive)) if len(positive) else 1.0, 1e-8) * width
    K = np.exp(-dist / den)
    v, u = linalg.eigh(K)
    select = v > max(1e-9, 1e-9 * v.max())
    whiten = u[:, select] / np.sqrt(v[select])
    xmap = np.exp(-cdist(x, landmark, metric=metric) / den) @ whiten
    tmap = np.exp(-cdist(test, landmark, metric=metric) / den) @ whiten
    return xmap, tmap


def kernel_fit(phi, y, tphi, pen):
    mu = phi.mean(0)
    ym = y.mean(0)
    phi = phi - mu
    gram = phi.T @ phi + np.eye(phi.shape[1]) * pen
    co = linalg.solve(gram, phi.T @ (y - ym), assume_a="pos")
    return ym + (tphi - mu) @ co


def kernel(x, y, test, kind, width, pen):
    phi, tt = kernel_design(x, test, kind, width)
    return kernel_fit(phi, y, tt, pen)


def bank(x, y, c, xt, ct):
    result = {}
    fx = {}
    features = y.shape[1]
    dc = []
    dt = []
    for site in range(x.shape[1]):
        d = diag_fit(x[:, site], y)
        dc.append(apply_diag(x[:, site], d))
        dt.append(apply_diag(xt[:, site], d))
        result[f"direct_{site}"] = dt[-1]
    dc = np.stack(dc, axis=1)
    dt = np.stack(dt, axis=1)
    w = 1 / np.maximum(np.median(abs(dc - y[:, None]), axis=0), 0.15) ** 2
    w /= w.sum(0)
    transfer = (dt * w).sum(1)
    baseline = (dc * w).sum(1)
    mx = np.median(x, axis=1)
    mt = np.median(xt, axis=1)
    result["same_feature_weighted"] = transfer
    result["direct_median"] = mt
    result["zero"] = np.zeros_like(transfer)
    cx = c - c.mean(0)
    tc = ct - c.mean(0)
    pos = np.c_[cx, cx**2]
    pt = np.c_[tc, tc**2]
    result["position"] = paired_linear(pos, y, pt, 0.3, ())["ridge"]
    for reg in (0.05, 0.5):
        for k, v in coral(mx, y, mt, reg).items():
            result[f"{k}_{reg}"] = v
    fx["median"] = (mx, mt)
    fx["full"] = (x.reshape(len(x), -1), xt.reshape(len(xt), -1))
    for label, (source, q) in fx.items():
        center, scale = standard(source)
        source = np.clip((source - center) / scale, -12, 12)
        q = np.clip((q - center) / scale, -12, 12)
        for reg in (0.05, 0.5):
            vals = paired_linear(source, y, q, reg, (2, 6, 12))
            for k, v in vals.items():
                result[f"{k}_{label}_{reg}"] = v
        for kind in ("rbf", "laplace"):
            for width in (0.5, 2.0):
                phi, tphi = kernel_design(source, q, kind, width)
                both = np.c_[y, y - baseline]
                for pen in (0.15, 1.5):
                    estimate = kernel_fit(phi, both, tphi, pen)
                    result[f"kernel_{kind}_{label}_{width}_{pen}"] = estimate[
                        :, :features
                    ]
                    result[f"kernelres_{kind}_{label}_{width}_{pen}"] = (
                        transfer + estimate[:, features:]
                    )
        result["robust_linear_" + label] = robust_change(
            source, y, q, 0.3 * len(source)
        )
    diag = []
    for f in range(features):
        a = x[:, :, f]
        t = xt[:, :, f]
        diag.append(paired_linear(a, y[:, [f]], t, 0.3, ())["ridge"][:, 0])
    result["same_feature_ridge"] = np.stack(diag, axis=1)
    return result


def estimate(x, y, c, xt, ct, ids):
    folds = fold_roles(ids)
    if np.min(np.bincount(folds)) < 2:
        raise ValueError("At least ten chemistry anchors are required")
    oof = {}
    for f in range(5):
        val = folds == f
        for k, v in bank(x[~val], y[~val], c[~val], x[val], c[val]).items():
            oof.setdefault(k, np.empty_like(y))[val] = v
    labels = sorted(oof)
    risk = {k: float(np.mean(abs(oof[k] - y))) for k in labels}
    families = (
        "coral_",
        "paired_",
        "rrr_",
        "cca_",
        "kernel_",
        "kernelres_",
        "ridge_",
        "robust_linear_",
        "same_feature_",
    )
    winners = {
        fam: min((k for k in labels if k.startswith(fam)), key=risk.get)
        for fam in families
    }
    weights = mixed(oof, y)
    estimates = bank(x, y, c, xt, ct)
    for fam, win in winners.items():
        estimates["cv_" + fam.rstrip("_")] = estimates[win]
    estimates["equal_family"] = np.mean([estimates[k] for k in winners.values()], 0)
    estimates["alignment_stack"] = combine(estimates, weights)
    return estimates, dict(choices=winners, weights=weights, cv_error=risk)


def execute(z, receivers, donors):
    a = z["anchor"]
    ids = z["ids"]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Repeated compound registry IDs")
    x = np.stack([np.nanmean(z[f"profile{s}"], axis=0) for s in donors], axis=1)
    out = {}
    for s in receivers:
        p = z[f"profile{s}"]
        coords = np.nanmean(z[f"coords{s}"], axis=0)
        if np.isfinite(p[:, ~a]).any():
            raise ValueError("Held-target profiles are present in inputs")
        y = np.full(p.shape[1:], np.nan)
        y[a] = np.nanmean(p[:, a], axis=0)
        eligible = np.isfinite(x).all((1, 2)) & np.isfinite(coords).all(1)
        train = a & eligible & np.isfinite(y).all(1)
        held = ~a & eligible
        est, params = estimate(
            x[train], y[train], coords[train], x[held], coords[held], ids[train]
        )
        keys = sorted(est)
        output = np.stack([est[k] for k in keys], axis=1)
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite forecast")
        out[f"labels{s}"] = np.array(keys)
        out[f"ids{s}"] = ids[held]
        out[f"anchors{s}"] = ids[train]
        out[f"values{s}"] = output.astype("f4")
        out[f"settings{s}"] = np.array(json.dumps(params))
        print(s, len(keys), train.sum(), held.sum(), file=sys.stderr, flush=True)
    return out


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as z, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = execute(
            z,
            [int(s) for s in sys.argv[1].split(",")],
            [int(s) for s in sys.argv[2].split(",")],
        )
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    sys.stdout.buffer.write(b.getvalue())
