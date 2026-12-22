"""Condition 24-hour protein ranks on the measured signatures of independent laboratories."""

import argparse
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from repeat_dry_mass_score import immutable
from repeat_turnover_reliability import SOURCE, read
from repeat_turnover_sparse_source import save_npz
from scipy.special import ndtr, ndtri
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def normal_score(ref, query):
    ref = np.asarray(ref, float)
    ref = np.sort(ref[np.isfinite(ref)])
    query = np.asarray(query, float)
    if not len(ref):
        return np.full_like(query, np.nan)
    lo = np.searchsorted(ref, query, "left")
    hi = np.searchsorted(ref, query, "right")
    probability = (lo + hi + 1) / (2 * (len(ref) + 1))
    return np.where(np.isfinite(query), ndtri(probability), np.nan)


def positive(matrix):
    eig, vec = np.linalg.eigh(matrix)
    fixed = (vec * np.maximum(eig, 0.04)) @ vec.T
    scale = np.sqrt(np.diag(fixed))
    return fixed / np.outer(scale, scale)


def correlation(x):
    observed = np.isfinite(x)
    out = np.eye(x.shape[1])
    for j in range(x.shape[1]):
        for i in range(j):
            use = observed[:, i] & observed[:, j]
            n = use.sum()
            if n > 2:
                left = x[use, i]
                right = x[use, j]
                if np.std(left) > 1e-8 and np.std(right) > 1e-8:
                    out[i, j] = out[j, i] = (
                        np.corrcoef(left, right)[0, 1] * n / (n + 30)
                    )
    return out


def conditional(correlation_matrix, features, early_variance):
    # Reuse the covariance solve for identical missing-source patterns. A
    # one-dimensional variance correction changes only the receiving early channel.
    patterns, inverse = np.unique(np.isfinite(features), axis=0, return_inverse=True)
    y = np.zeros(len(features))
    for j, mask in enumerate(patterns):
        rows = np.flatnonzero(inverse == j)
        cols = np.flatnonzero(mask)
        if not len(cols):
            continue
        cov = correlation_matrix[np.ix_(cols, cols)]
        inv = np.linalg.inv(cov)
        cross = correlation_matrix[-1, cols] @ inv
        measured = features[np.ix_(rows, cols)]
        mean = measured @ cross
        if cols[0] == 0:
            variance = early_variance[rows]
            mean -= (
                variance * cross[0] * (measured @ inv[0]) / (1 + variance * inv[0, 0])
            )
        y[rows] = mean
    return y


def histories(target, panels):
    receiving = panels[target]
    sources = {s: p for s, p in panels.items() if p["lab"] != receiving["lab"]}
    genes = sorted(
        {g for p in sources.values() for g in p["gene"] if not g.startswith("@")}
    )
    by_gene = {g: i for i, g in enumerate(genes)}
    laboratories = defaultdict(list)
    for p in sources.values():
        idx = np.array([by_gene.get(g, -1) for g in p["gene"]])
        valid = idx >= 0
        early = np.nanmedian(p["early"], axis=1)
        measurements = np.column_stack(
            [normal_score(x[valid], x[valid]) for x in (early, p["late"])]
        )
        mat = np.full((len(genes), 2), np.nan)
        mat[idx[valid]] = measurements
        laboratories[p["lab"]].append(mat)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        whole = np.column_stack(
            [np.nanmedian(laboratories[k], axis=0) for k in sorted(laboratories)]
        )
    rows = np.array([by_gene.get(g, -1) for g in receiving["gene"]])
    selected = np.full((len(rows), whole.shape[1]), np.nan)
    selected[rows >= 0] = whole[rows[rows >= 0]]
    return selected, correlation(whole)


def forecast(panel, external, external_cov):
    early = panel["early"]
    y = panel["late"]
    fit = panel["anchor"] & np.isfinite(y)
    query = ~panel["anchor"]
    q = np.nanmedian(early, axis=1)
    n = np.isfinite(early).sum(1)
    sigma = np.nanstd(early, axis=1) / np.sqrt(n)
    # A single available replicate cannot by itself establish zero measurement error.
    # Use the local calibration median repeat standard error when one is available.
    ref = sigma[fit & (n >= 2)]
    if len(ref):
        sigma = np.where(n < 2, np.median(ref), sigma)
    measured = normal_score(q[fit], q)
    target_rank = normal_score(y[fit], y[fit])
    noise = np.square(
        (normal_score(q[fit], q + sigma) - normal_score(q[fit], q - sigma)) / 2
    )
    x = np.c_[measured, external]
    c = correlation(np.c_[x[fit], target_rank])
    c[1:-1, 1:-1] = external_cov
    common = positive(c)
    independent = c.copy()
    independent[1:-1, 1:-1] = np.eye(external.shape[1])
    prob = lambda z: np.quantile(y[fit], ndtr(z))
    out = {
        "gaussian/physical_noise": prob(conditional(common, x[query], noise[query])),
        "gaussian/no_noise": prob(conditional(common, x[query], np.zeros(query.sum()))),
        "gaussian/independent_sources": prob(
            conditional(positive(independent), x[query], noise[query])
        ),
        "local/isotonic": IsotonicRegression(out_of_bounds="clip")
        .fit(q[fit], y[fit])
        .predict(q[query]),
    }
    support = panel["support"]
    full = np.c_[
        np.nan_to_num(x),
        np.isfinite(x),
        noise,
        q,
        n,
        n / early.shape[1],
        sigma,
        np.nan_to_num(np.log1p(support), nan=-1),
    ]
    for name, model in (
        ("ridge/direct", make_pipeline(StandardScaler(), Ridge(alpha=15.0))),
        ("ridge/rank", make_pipeline(StandardScaler(), Ridge(alpha=15.0))),
        (
            "extra_trees",
            ExtraTreesRegressor(
                n_estimators=96,
                min_samples_leaf=6,
                max_features=0.8,
                n_jobs=1,
                random_state=437,
            ),
        ),
        (
            "absolute_boost",
            HistGradientBoostingRegressor(
                loss="absolute_error",
                max_iter=100,
                max_leaf_nodes=12,
                min_samples_leaf=12,
                l2_regularization=1,
                random_state=437,
            ),
        ),
    ):
        model.fit(full[fit], target_rank if name == "ridge/rank" else y[fit])
        estimate = model.predict(full[query])
        out[name] = prob(estimate) if name == "ridge/rank" else np.clip(estimate, 0, 1)
    return out


def run(root, output):
    output.mkdir(exist_ok=True, parents=True)
    sites = {s: read(root, s, d, t) for s, (d, t) in SOURCE.items()}
    report = {}
    for s, p in sites.items():
        fit = p["anchor"] & np.isfinite(p["late"])
        query = ~p["anchor"]
        y = p["late"][query]
        ok = np.isfinite(y)
        summary = {
            "calibration": int(fit.sum()),
            "issued": int(query.sum()),
            "measured": int(ok.sum()),
            "lab": p["lab"],
        }
        report[s] = summary
        if fit.sum() < 30 or ok.sum() < 50:
            continue
        hist, cov = histories(s, sites)
        bank = forecast(p, hist, cov)
        names = sorted(bank)
        values = np.column_stack([bank[n] for n in names])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite held forecast")
        errors = np.abs(values[ok] - y[ok, None]).mean(0)
        summary["mae"] = dict(zip(names, errors.tolist(), strict=True))
        save_npz(
            output / (s + ".npz"),
            {
                "ids": p["gene"][query],
                "names": np.array(names),
                "values": values,
                "observed": y,
            },
        )
        print(
            s,
            names[np.argmin(errors)],
            summary["mae"]["gaussian/physical_noise"],
            float(errors.min()),
            flush=True,
        )
    immutable(output / "development.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("analyses", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    run(args.analyses, args.output)
