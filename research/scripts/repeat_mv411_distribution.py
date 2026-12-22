"""Finite-grid quantile forecasts and per-gene proper scores for apparent RNA rates."""

import numpy as np
from scipy.special import ndtri

LEVELS = np.arange(1, 20) / 20.0


def empirical(observed, fit_center, fit_scale, query_center, query_scale):
    """Use training-fold signed residuals once; the query supplies center and scale only."""
    if not (np.all(fit_scale > 0) and np.all(query_scale > 0)):
        raise ValueError("Require positive predictive scales")
    residual = (observed - fit_center) / fit_scale
    if not np.isfinite(residual).all():
        raise ValueError("Invalid training residuals")
    return query_center[:, None] + query_scale[:, None] * np.quantile(residual, LEVELS)


def quantile_loss(observed, quantiles):
    if (
        quantiles.shape != (len(observed), len(LEVELS))
        or not np.isfinite(quantiles).all()
        or np.any(np.diff(quantiles, axis=1) < 0)
    ):
        raise ValueError("Require finite ordered quantiles on the registered grid")
    errors = observed[:, None] - quantiles
    return 2 * np.maximum(LEVELS * errors, (LEVELS - 1) * errors).mean(1)


def ordinary_fields(bank, folds, lab, observed):
    names = bank["names"].tolist()
    sn = bank["sd_names"].tolist()
    out = {}
    np.testing.assert_array_equal(names, folds["names"])
    np.testing.assert_array_equal(sn, folds["sd_names"])
    fits = folds[lab + "_values"]
    scales = folds[lab + "_sd"]
    q = bank[lab + "_values"]
    qs = bank[lab + "_sd"]
    keep = np.isfinite(observed)
    y = observed[keep]
    fits = fits[keep]
    scales = scales[keep]
    assert np.isfinite(fits).all() and np.isfinite(scales).all() and len(names) == 40
    out["empirical/calibration"] = np.tile(np.quantile(y, LEVELS), (len(q), 1))
    for k, s in enumerate(sn):
        m = "gaussian_pool" if s == "gaussian_pool/robust_width" else s
        out["normal/" + s] = q[:, names.index(m), None] + qs[:, k, None] * ndtri(LEVELS)
    no_prior = sn.index("no_gene_prior")
    for j, n in enumerate(names):
        out["global/" + n] = empirical(
            y, fits[:, j], np.ones(len(y)), q[:, j], np.ones(len(q))
        )
        out["scaled/" + n] = empirical(
            y, fits[:, j], scales[:, no_prior], q[:, j], qs[:, no_prior]
        )
    return out
