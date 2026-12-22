"""Hierarchical and kernel competitors for predicting receiver cell bodies from nuclei and an earlier assay."""

import io
import json
import sys
import warnings
import numpy as np
from scipy import linalg
from repeat_painting import standard, diag_fit, apply_diag, mixed, combine
from repeat_painting_alignment import (
    paired_linear,
    kernel_design,
    kernel_fit,
    fold_roles,
)


def block_calibration(x, local, g, y, xt, lt, gt, pen, plate_pen, robust):
    """Solve the joint penalized regression via a Schur complement for each plate."""
    X = np.c_[np.ones(len(x)), x]
    T = np.c_[np.ones(len(xt)), xt]
    Z = np.c_[np.ones(len(x)), local]
    Zt = np.c_[np.ones(len(xt)), lt]
    shape = X.shape[1]
    penalty = np.diag(np.r_[0.0, np.repeat(pen, shape - 1)])
    weights = np.ones(len(x))
    groups = [(np.flatnonzero(g == k), np.flatnonzero(gt == k)) for k in np.unique(g)]
    for step in range(4 if robust else 1):
        right = (X.T * weights) @ y
        gram = (X.T * weights) @ X + penalty
        blocks = []
        for ix, iq in groups:
            z = Z[ix]
            wx = z.T * weights[ix]
            fact = linalg.cho_factor(wx @ z + plate_pen * np.eye(z.shape[1]))
            cross = wx @ X[ix]
            local_y = wx @ y[ix]
            invx = linalg.cho_solve(fact, cross)
            invy = linalg.cho_solve(fact, local_y)
            gram -= cross.T @ invx
            right -= cross.T @ invy
            blocks.append((ix, iq, invx, invy))
        beta = linalg.solve(gram, right, assume_a="pos")
        fitted = X @ beta
        out = T @ beta
        # Coefficients of an uncalibrated plate revert exactly to global.
        for ix, iq, invx, invy in blocks:
            b = invy - invx @ beta
            fitted[ix] += Z[ix] @ b
            out[iq] += Zt[iq] @ b
        if robust:
            residual = abs(y - fitted)
            scale = np.maximum(np.median(residual, axis=0), 0.10)
            weights = 1 / np.maximum(np.median(residual / scale, axis=1), 1)
    return out


def standardized(x, xt):
    m, s = standard(x)
    return np.clip((x - m) / s, -12, 12), np.clip((xt - m) / s, -12, 12)


def nucleus_bank(d, n, g, y, dt, nt, gt):
    f = y.shape[1]
    body = d[:, :f]
    bt = dt[:, :f]
    x, xt = standardized(np.c_[d, n], np.c_[dt, nt])
    nx, nxt = standardized(n, nt)
    body_fit = diag_fit(body, y)
    nuc_fit = diag_fit(n, y)
    base = {
        "none": (np.zeros_like(y), np.zeros_like(nt)),
        "body": (apply_diag(body, body_fit), apply_diag(bt, body_fit)),
        "nucleus": (apply_diag(n, nuc_fit), apply_diag(nt, nuc_fit)),
    }
    p = {"body_diagonal": base["body"][1], "nuclear_diagonal": base["nucleus"][1]}
    for r in (0.05, 0.5):
        reg = paired_linear(x, y, xt, r, (2, 5))
        for k, v in reg.items():
            p[f"{k}_{r}"] = v
        p[f"nucleus_only_ridge_{r}"] = paired_linear(nx, y, nxt, r, ())["ridge"]
    response = np.concatenate([y - pr for pr, _ in base.values()], axis=1)
    for kernel in ("rbf", "laplace"):
        for width in (0.5, 2.0):
            phi, tphi = kernel_design(x, xt, kernel, width)
            for penalty in (0.15, 1.5):
                pred = kernel_fit(phi, response, tphi, penalty)
                for j, (k, (_, pt)) in enumerate(base.items()):
                    p[f"kernel_{kernel}_{width}_{penalty}_{k}"] = (
                        pt + pred[:, j * f : (j + 1) * f]
                    )
    # Block-specific landmark features reward local smooth deviations even
    # when anchor count is insufficient for a full per-plate kernel matrix.
    px, pt = kernel_design(x, xt, "rbf", 1.0)
    # Use the leading training eigenvectors of the Nyström features to reduce
    # the dimensions of each plate's random-effects representation.
    center = px.mean(0)
    _, vec = linalg.eigh((px - center).T @ (px - center))
    local_nl = np.c_[nx, (px - center) @ vec[:, -10:]]
    qlocal = np.c_[nxt, (pt - center) @ vec[:, -10:]]
    for name, xx, tt in (("linear", x, xt), ("rbf", px, pt)):
        for pen in (6.0, 32.0) if name == "linear" else (0.2, 2.0):
            for spen in (3.0, 24.0, 100.0):
                reg = block_calibration(
                    xx, local_nl, g, response, tt, qlocal, gt, pen, spen, False
                )
                for j, (k, (_, off)) in enumerate(base.items()):
                    p[f"hierarchical_{name}_{pen}_{spen}_{k}"] = (
                        off + reg[:, j * f : (j + 1) * f]
                    )
                reg = block_calibration(
                    xx, local_nl, g, y, tt, qlocal, gt, pen, spen, True
                )
                p[f"robust_hierarchical_{name}_{pen}_{spen}"] = reg
    # A pure plate-only paired response is allowed the same global intercept
    # prior as any sparse plate-specific calibration.
    for spen in (3.0, 24.0):
        p[f"local_only_{spen}"] = block_calibration(
            np.zeros((len(y), 0)),
            x,
            g,
            y,
            np.zeros((len(nt), 0)),
            xt,
            gt,
            1.0,
            spen,
            False,
        )
    return p


def estimate(d, n, g, y, dt, nt, gt, ids):
    folds = fold_roles(ids)
    oof = {}
    for f in range(5):
        val = folds == f
        for k, v in nucleus_bank(
            d[~val], n[~val], g[~val], y[~val], d[val], n[val], g[val]
        ).items():
            oof.setdefault(k, np.empty_like(y))[val] = v
    risk = {k: float(np.mean(abs(v - y))) for k, v in oof.items()}
    terms = (
        "rrr_",
        "cca_",
        "kernel_",
        "hierarchical_linear_",
        "hierarchical_rbf_",
        "robust_hierarchical_",
        "local_only_",
    )
    wins = {
        term: min((k for k in oof if k.startswith(term)), key=risk.get)
        for term in terms
    }
    weights = mixed(oof, y)
    p = nucleus_bank(d, n, g, y, dt, nt, gt)
    for key, k in wins.items():
        p["cv_" + key.rstrip("_")] = p[k]
    p["equal_family"] = np.mean([p[k] for k in wins.values()], 0)
    p["alignment_stack"] = combine(p, weights)
    return p, dict(choices=wins, weights=weights, cv_error=risk)


def execute(z):
    ids = z["ids"]
    a = z["anchor"]
    out = {}
    d = np.nanmean(z["profile9"], axis=0)
    for site in (5, 11):
        body = z[f"profile{site}"]
        nn = z[f"nuclei{site}"]
        if np.isfinite(body[:, ~a]).any():
            raise ValueError("Held cell-body outcomes in inputs")
        n = np.nanmean(nn, axis=0)
        y = np.full((len(ids), 8), np.nan)
        y[a] = np.nanmean(body[:, a, :8], axis=0)
        coords = np.nanmean(z[f"coords{site}"], axis=0)
        groups = z[f"plates{site}"][
            np.argmax(np.isfinite(z[f"coords{site}"]).all(2), axis=0)
        ]
        fields = np.c_[
            d, coords, coords**2, np.nan_to_num(np.nanmean(z["coords9"], axis=0))
        ]
        usable = (
            np.isfinite(d).all(1) & np.isfinite(n).all(1) & np.isfinite(coords).all(1)
        )
        cal = a & usable & np.isfinite(y).all(1)
        held = ~a & usable
        est, settings = estimate(
            fields[cal],
            n[cal],
            groups[cal],
            y[cal],
            fields[held],
            n[held],
            groups[held],
            ids[cal],
        )
        names = sorted(est)
        output = np.stack([est[k] for k in names], axis=1)
        if not np.isfinite(output).all():
            raise ValueError("Invalid reduced-channel forecast")
        out[f"labels{site}"] = np.array(names)
        out[f"ids{site}"] = ids[held]
        out[f"anchors{site}"] = ids[cal]
        out[f"values{site}"] = output.astype("f4")
        out[f"settings{site}"] = np.array(json.dumps(settings))
        print(site, len(names), cal.sum(), held.sum(), file=sys.stderr, flush=True)
    return out


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as z, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = execute(z)
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    sys.stdout.buffer.write(b.getvalue())
