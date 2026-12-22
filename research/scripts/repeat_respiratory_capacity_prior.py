"""Predict a new assay well from OCRbayes priors without a post-assay cell count."""

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc


def prior_particles(log2_samples):
    # All lognormal parameters and the four-way positive order come from the authors' Stan program.
    z = ndtri(qmc.Sobol(d=19, scramble=True, seed=31081).random_base2(log2_samples))
    true = np.array([-0.74, -0.28, 0.75, 1.26]) + z[:, :4] * np.array(
        [0.32, 0.32, 0.29, 0.30]
    )
    keep = (np.diff(true, axis=1) > 0).all(1)
    true = true[keep][:, [2, 1, 3]]
    z = z[keep]
    plate = np.exp(-1.18 + 0.05 * z[:, 4:7])
    well = np.exp(-1.62 + 0.53 * z[:, 7:10])
    observation = np.exp(-3.23 + 0.79 * z[:, 10:13])
    shared = plate**2 + well**2
    # Conditional on the model parameters the geometric mean of three early readings is Gaussian on the log scale.
    v = shared + observation**2 / 3
    # The forecast target is the median of three raw cycles. Its independent noise is the median of three normal residuals.
    late = (
        true[:, 2]
        + np.sqrt(shared[:, 2]) * z[:, 14]
        + observation[:, 2] * np.median(z[:, 15:18], axis=1)
    )
    return true[:, :2], observation[:, :2], v[:, :2], late, z[:, 13]


def predict_prior(frame, log2_samples=14):
    b = frame[["basal0", "basal1", "basal2"]].to_numpy(float)
    l = frame[["leak0", "leak1", "leak2"]].to_numpy(float)
    raw = np.stack([b, l], axis=1)
    positive = (raw > 0).all(axis=2)
    lograw = np.log(np.where(raw > 0, raw, 1))
    mean = lograw.mean(axis=2)
    spread = ((lograw - mean[:, :, None]) ** 2).sum(axis=2)
    native = np.median(raw, axis=2)
    native[positive] = np.exp(mean[positive])
    fixed_b = native[:, 0] * np.exp(1.26 - 0.75)
    fixed_l = native[:, 1] * np.exp(1.26 + 0.28)
    fitted = fixed_b.copy()
    mu, sigma, var, late, noise = prior_particles(log2_samples)
    for i, mask in enumerate(positive):
        if not mask.any():
            continue
        obs = mean[i, mask]
        ss = spread[i, mask]
        prior = mu[:, mask]
        within = sigma[:, mask]
        known_var = var[:, mask]
        # Removing the common unknown log cell amount leaves the basal-to-leak contrast and
        # the two within-phase residual sums of squares as evidence about each particle.
        log_weight = (-2 * np.log(within) - ss / (2 * within**2)).sum(axis=1)
        if mask.all():
            diff = (obs[0] - obs[1]) - (prior[:, 0] - prior[:, 1])
            v = known_var.sum(axis=1)
            log_weight -= 0.5 * (np.log(v) + diff**2 / v)
        precision = 1 / known_var
        scale_var = 1 / precision.sum(axis=1)
        log_amount = ((obs - prior) * precision).sum(axis=1) * scale_var
        forecast = late + log_amount + np.sqrt(scale_var) * noise
        order = np.argsort(forecast)
        weights = np.exp(log_weight[order] - log_weight.max())
        idx = np.searchsorted(np.cumsum(weights), weights.sum() / 2)
        fitted[i] = np.exp(forecast[order[idx]])
    return {
        "published_basal_ratio": fixed_b,
        "published_oligomycin_ratio": fixed_l,
        "ordered_two_phase": fitted,
    }
