"""Estimate latent RNA labeling states from finite molecule counts in calibration genes."""

import hashlib
import numpy as np
from scipy.special import expit, logsumexp, ndtr
from sklearn.mixture import GaussianMixture


def fold(gene):
    return (
        int.from_bytes(
            hashlib.sha256(("chase-calibration-fold/" + gene).encode()).digest()[:4],
            "big",
        )
        % 4
    )


def odds_and_noise(labeled, unlabeled):
    # Jeffreys half counts stabilize saturated proportions. For an empty pool,
    # its neutral log odds carry virtually no information in the likelihood.
    z = np.log((labeled + 0.5) / (unlabeled + 0.5))
    noise = 1 / (labeled + 0.5) + 1 / (unlabeled + 0.5)
    return z, np.where(labeled + unlabeled > 0, noise, 1e5)


def measured_state(counts, precursor):
    c = np.asarray(counts, float)
    pairs = [(0, 1), (4, 5)]
    if precursor:
        pairs.extend([(2, 3), (6, 7)])
    measured = [odds_and_noise(c[:, i], c[:, j]) for i, j in pairs]
    depths = np.column_stack([np.log1p(c[:, i] + c[:, j]) for i, j in pairs])
    return np.column_stack([*(m for m, _ in measured), depths]), np.column_stack(
        [*(v for _, v in measured), np.zeros_like(depths)]
    )


def conditional_normal(observed, noise, center, covariance):
    # The unobserved values follow a multivariate normal. The observed dimensions
    # occupy the first columns and have independent count-dependent measurement noise.
    n, d = observed.shape
    obs_cov = np.broadcast_to(covariance[:d, :d], (n, d, d)).copy()
    ix = np.arange(d)
    obs_cov[:, ix, ix] += noise
    diff = observed - center[:d]
    rhs = np.concatenate(
        [diff[:, :, None], np.broadcast_to(covariance[:d, :], (n, d, len(center)))],
        axis=2,
    )
    solution = np.linalg.solve(obs_cov, rhs)
    center_cond = center + (solution[:, :, 0] @ covariance[:d, :])
    cov_cond = covariance - covariance[:, :d] @ solution[:, :, 1:]
    sign, logdet = np.linalg.slogdet(obs_cov)
    if (sign <= 0).any():
        raise ValueError("Nonpositive covariance in the measurement model")
    logp = -0.5 * (
        d * np.log(2 * np.pi) + logdet + np.einsum("ni,ni->n", diff, solution[:, :, 0])
    )
    return logp, center_cond, cov_cond


def floor_covariance(cov):
    eigenvalues, eigenvectors = np.linalg.eigh((cov + cov.T) / 2)
    return (eigenvectors * np.maximum(eigenvalues, 0.012)) @ eigenvectors.T


def mixture_median(weights, means, variances):
    sd = np.sqrt(np.maximum(variances, 1e-10))
    low = np.min(means - 10 * sd, axis=1)
    high = np.max(means + 10 * sd, axis=1)
    for _ in range(38):
        mid = (low + high) / 2
        below = (weights * ndtr((mid[:, None] - means) / sd)).sum(axis=1) < 0.5
        low = np.where(below, mid, low)
        high = np.where(below, high, mid)
    return (low + high) / 2


def mixture_predict(counts, later, query, precursor, components, use_noise):
    x, var = measured_state(counts, precursor)
    q, qvar = measured_state(query, precursor)
    y, yvar = odds_and_noise(*later.T)
    z = np.column_stack([x, y])
    obsvar = np.column_stack([var, yvar])
    shift = z.mean(axis=0)
    scale = np.maximum(z.std(axis=0), 0.15)
    z = (z - shift) / scale
    q = (q - shift[:-1]) / scale[:-1]
    obsvar = obsvar / scale**2
    qvar = qvar / scale[:-1] ** 2
    mixture = GaussianMixture(
        n_components=components,
        covariance_type="full",
        reg_covar=0.012,
        random_state=53,
        n_init=2,
        max_iter=120,
    ).fit(z)
    weights = mixture.weights_
    centers = mixture.means_
    covs = mixture.covariances_
    if use_noise:
        # The posterior covariance contributes to the M step even when a measured
        # log odds appears at its conditional mean.
        for _ in range(16):
            conditionals = [
                conditional_normal(z, obsvar, m, c) for m, c in zip(centers, covs)
            ]
            logp = np.stack([a for a, _, _ in conditionals], axis=1) + np.log(weights)
            resp = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
            weights = resp.mean(axis=0)
            for k, (_, means, uncert) in enumerate(conditionals):
                w = resp[:, k] / resp[:, k].sum()
                centers[k] = w @ means
                dev = means - centers[k]
                covs[k] = floor_covariance(
                    np.einsum("i,ijk->jk", w, uncert) + dev.T @ (w[:, None] * dev)
                )
    else:
        qvar = np.zeros_like(qvar)
    parts = [conditional_normal(q, qvar, m, c) for m, c in zip(centers, covs)]
    logp = np.stack([p for p, _, _ in parts], axis=1) + np.log(weights)
    weights = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
    med = mixture_median(
        weights,
        np.column_stack([m[:, -1] for _, m, _ in parts]),
        np.column_stack([c[:, -1, -1] for _, _, c in parts]),
    )
    return expit(med * scale[-1] + shift[-1])


def calibration_run(packet, selected_fold):
    from repeat_rna_splicing_issue import train_conventional
    from repeat_rna_splicing_model import physics_bank

    genes, sites, counts, later = [
        packet[k] for k in ("train_genes", "train_sites", "train_counts", "later")
    ]
    y = later[:, 0] / later.sum(axis=1)
    assignments = np.array([fold(g) for g in genes])
    forecasts = {}
    for omit in [selected_fold]:
        fit = assignments != omit
        test = ~fit
        partial = {
            "train_y": y[fit],
            "train_counts": counts[fit],
            "train_sites": sites[fit],
            "query_counts": counts[test],
            "query_sites": sites[test],
        }
        b = train_conventional(partial)
        physical, _ = physics_bank(counts[fit], y[fit], sites[fit], counts[test])
        b.update(physical)
        for k, v in b.items():
            forecasts.setdefault(k, np.full(len(y), np.nan))[test] = v
        for site in np.unique(sites):
            tr = fit & (sites == site)
            recv = test & (sites == site)
            for both in (True, False):
                for components in (1, 2, 4):
                    for noise in (True, False):
                        label = f"measurement/{'both' if both else 'mature'}_{components}_{'corrected' if noise else 'ordinary'}"
                        forecasts.setdefault(label, np.full(len(y), np.nan))[recv] = (
                            mixture_predict(
                                counts[tr],
                                later[tr],
                                counts[recv],
                                both,
                                components,
                                noise,
                            )
                        )
    if any(not np.isfinite(p[assignments == selected_fold]).all() for p in forecasts.values()):
        raise ValueError("Missing out-of-fold forecasts")
    return forecasts, assignments
