"""Calibrate the magnitude of an external RNA rate with early measurements and sparse late labels."""
import hashlib

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from vhcell.rna_retention import retention_basis


def early_scale(early_change, two_hour_prior):
    """Estimate the local magnitude of a donor rate from four-hour measurements alone."""
    early, rate = (np.asarray(v, dtype=float) for v in (early_change, two_hour_prior))
    if early.ndim != 1 or rate.shape != early.shape or not len(rate) or not np.isfinite(early+rate).all():
        raise ValueError('Expected paired, finite four-hour changes and two-hour priors')
    driver = 2 * (rate - np.median(rate))
    if not np.any(driver):
        return 0.
    observations = early - np.median(early)

    def objective(scale):
        residual = observations - scale * driver
        return np.hypot(residual - np.median(residual), .02).mean()

    fit = minimize_scalar(objective, bounds=(0., 3.), method='bounded', options={'xatol': 1e-8})
    if not fit.success:
        raise RuntimeError(f'Could not estimate the early RNA scale: {fit.message}')
    return min((0., float(fit.x), 3.), key=objective)


def calibration_rows(genes, eligible, budget):
    """Select a reproducible nested set of local gene measurements without reading any response."""
    genes, eligible = np.asarray(genes), np.asarray(eligible)
    if (genes.ndim != 1 or eligible.dtype != bool or eligible.shape != genes.shape
            or len(set(genes)) != len(genes) or not 0 <= budget <= eligible.sum() or int(budget) != budget):
        raise ValueError('Expected a unique gene roster and a feasible integer calibration budget')
    ids = np.flatnonzero(eligible)
    ordered = sorted(ids, key=lambda i: hashlib.sha256(('actd-local-budget/'+str(genes[i])).encode()).digest())
    mask = np.zeros(len(genes), dtype=bool)
    mask[ordered[:int(budget)]] = True
    return mask


def fit_adapted_retention(early, prior, rank, local, outcome, source_coefficients, prior_count):
    """Fit local slopes while shrinking their gene-level predictions toward a source study.

    The feature rows are the eligible early-measured landmarks only. The local mask
    defines which of those rows carry a measured six-hour outcome. The intercept
    absorbs the arbitrary library origin in the selected local measurements.
    """
    features = retention_basis(early, prior, rank)
    local, y, source = np.asarray(local), np.asarray(outcome, dtype=float), np.asarray(source_coefficients, dtype=float)
    if (local.dtype != bool or local.shape != (len(features),) or not local.any() or y.shape != local.shape
            or not np.isfinite(y[local]).all() or source.shape != (5,) or not np.isfinite(source).all()
            or not np.isfinite(prior_count) or prior_count < 0):
        raise ValueError('Expected selected local labels, source coefficients and a nonnegative prior count')
    selected = np.column_stack((features[local],np.ones(local.sum())))
    centered = features - np.mean(features, axis=0)
    weight = prior_count / local.sum()

    def objective(coeff):
        residual = selected @ coeff - y[local]
        loss = np.hypot(residual, .02)
        transfer = centered @ (coeff[:4] - source[:4])
        distance = np.hypot(transfer, .02)
        grad = selected.T @ (residual / loss) / len(loss)
        grad[:4] += weight * (centered.T @ (transfer / distance)) / len(distance)
        return float(loss.mean() + weight * distance.mean()), grad

    initial = np.r_[source[:4],np.median(y[local]-features[local]@source[:4])]
    constraints = [{'type': 'ineq', 'fun': lambda c: np.array([c[1]-c[0], c[2]-c[3]])}]
    fit = minimize(objective, initial, jac=True, method='SLSQP', bounds=[(0.,2.)]*2+[(0.,3.)]*2+[(None,None)],
                   constraints=constraints, options={'ftol': 1e-12, 'maxiter': 400})
    if not fit.success:
        raise RuntimeError(f'Could not adapt RNA retention: {fit.message}')
    return fit.x
