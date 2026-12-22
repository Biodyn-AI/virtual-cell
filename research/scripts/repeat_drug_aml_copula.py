"""Estimate an unmeasured well from the distribution of four observed wells in one lab."""

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import rankdata
from sklearn.mixture import GaussianMixture


def conditional_median(observed, weights, means, covariances):
    """Condition each Gaussian on four observations, then invert the mixture CDF."""
    locations, scales, log_weights = [], [], []
    for weight, mean, cov in zip(weights, means, covariances, strict=True):
        cov_xx = cov[:4, :4]
        slope = np.linalg.solve(cov_xx, cov[:4, 4])
        difference = observed - mean[:4]
        locations.append(mean[4] + difference @ slope)
        scales.append(np.sqrt(max(1e-6, cov[4, 4] - cov[4, :4] @ slope)))
        radius = np.einsum(
            "ij,ij->i", difference, np.linalg.solve(cov_xx, difference.T).T
        )
        log_weights.append(
            np.log(weight) - 0.5 * (np.linalg.slogdet(cov_xx)[1] + radius)
        )
    center = np.array(locations)
    width = np.array(scales)[:, None]
    log_weights = np.array(log_weights)
    posterior = np.exp(log_weights - log_weights.max(axis=0))
    posterior /= posterior.sum(axis=0)
    low = (center - 8 * width).min(axis=0)
    high = (center + 8 * width).max(axis=0)
    for _ in range(24):
        midpoint = (low + high) / 2
        below = (posterior * ndtr((midpoint - center) / width)).sum(axis=0) < 0.5
        low = np.where(below, midpoint, low)
        high = np.where(below, high, midpoint)
    return (low + high) / 2


def forecast_distribution(
    calibrated, training_drugs, observed, query_drugs, components=3
):
    """Calibrated columns are four visible wells followed by the measured center."""
    calibrated, observed = np.asarray(calibrated), np.asarray(observed)
    training_drugs, query_drugs = np.asarray(training_drugs), np.asarray(query_drugs)
    if calibrated.shape != (len(training_drugs), 5) or observed.shape != (
        len(query_drugs),
        4,
    ):
        raise ValueError("Expected five calibration and four query wells")
    if not np.isfinite(calibrated).all() or not np.isfinite(observed).all():
        raise ValueError("Input well missing")
    if len(calibrated) < components or components < 1:
        raise ValueError("Insufficient calibration curves for the selected mixture")
    # Attenuate small drug panels toward the lab-wide location and dispersion.
    lab_location = np.median(calibrated, axis=0)
    lab_spread = np.maximum(
        0.06, np.subtract(*np.quantile(calibrated, [0.75, 0.25], axis=0))
    )
    standardized = np.empty_like(calibrated, dtype=float)
    standardized_query = np.empty_like(observed, dtype=float)
    query_center = np.empty(len(observed))
    query_scale = np.empty(len(observed))
    for drug in np.union1d(training_drugs, query_drugs):
        train = training_drugs == drug
        query = query_drugs == drug
        local = calibrated[train]
        location, spread = lab_location, lab_spread
        if len(local):
            weight = len(local) / (len(local) + 4.0)
            location = weight * np.median(local, axis=0) + (1 - weight) * lab_location
            iqr = np.subtract(*np.quantile(local, [0.75, 0.25], axis=0))
            spread = np.maximum(0.05, weight * iqr + (1 - weight) * lab_spread)
        standardized[train] = (local - location) / spread
        standardized_query[query] = (observed[query] - location[:4]) / spread[:4]
        query_center[query], query_scale[query] = location[4], spread[4]
    # The empirical marginal at the missing dose is learned from calibration patients only.
    ordered = np.sort(standardized, axis=0)
    probabilities = (np.arange(len(ordered)) + 0.5) / len(ordered)
    latent = ndtri((rankdata(standardized, axis=0) - 0.5) / len(ordered))
    latent_query = np.column_stack(
        [
            ndtri(np.interp(standardized_query[:, j], ordered[:, j], probabilities))
            for j in range(4)
        ]
    )
    mixture = GaussianMixture(
        n_components=components,
        reg_covar=0.015,
        max_iter=150,
        n_init=3,
        random_state=202612,
    )
    mixture.fit(latent)
    median = conditional_median(
        latent_query, mixture.weights_, mixture.means_, mixture.covariances_
    )
    return query_center + query_scale * np.interp(
        ndtr(median), probabilities, ordered[:, 4]
    )
