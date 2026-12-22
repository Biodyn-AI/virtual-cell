"""Estimate a labeled-RNA decay trajectory from two replicate count measurements."""

import numpy as np
from scipy.special import betaincinv, logsumexp


def _effective_counts(events, depth, depth_cap):
    weight = np.minimum(1, depth_cap / np.maximum(depth, 1))
    return (events * weight).sum(axis=-1), ((depth - events) * weight).sum(axis=-1)


def _quadrature(hit0, miss0, rate, baseline, strength, log_rate_sd):
    # Quantile integration adapts automatically to narrow starting fractions.
    beta_nodes, beta_weights = np.polynomial.legendre.leggauss(24)
    start = betaincinv((strength * baseline + hit0)[:, None],
                       (strength * (1 - baseline) + miss0)[:, None], (beta_nodes + 1) / 2)
    rate_nodes, rate_weights = np.polynomial.hermite.hermgauss(17)
    retention = np.exp(-2 * rate[:, None] * np.exp(np.sqrt(2) * log_rate_sd * rate_nodes))
    return start, retention, beta_weights, rate_weights


def reference_rate_evidence(events, depth, rates, *, baseline, strength, background, depth_cap, log_rate_sd):
    """Likelihood for relative turnover at each rate node from an independent historical time course.

    The historical assay has its own starting fraction and overall speed. Only its
    rate evidence transfers. A culture with no covered T contributes no evidence.
    """
    events, depth, rates = [np.asarray(v, dtype=float) for v in (events, depth, rates)]
    if (events.ndim != 3 or events.shape[1] != 3 or events.shape != depth.shape or rates.shape != (len(events),)
            or not all(np.isfinite(v).all() for v in (events, depth, rates)) or (rates < 0).any()
            or (events < 0).any() or (events > depth).any() or not 0 < baseline < 1
            or not 0 <= background < 1 or not strength > 0 or not depth_cap > 0
            or not np.isfinite(strength) or not np.isfinite(log_rate_sd) or log_rate_sd < 0):
        raise ValueError("Invalid reference time course or turnover prior")
    hits, misses = _effective_counts(events, depth, depth_cap)
    start, retention, weights, _ = _quadrature(hits[:, 0], misses[:, 0], rates, baseline, strength, log_rate_sd)
    log_likelihood = np.zeros((len(events), len(weights), retention.shape[1]))
    for time in (1, 2):
        fraction = background + (start[:, :, None] - background) * retention[:, None, :] ** time
        fraction = np.clip(fraction, np.finfo(float).tiny, np.nextafter(1., 0.))
        log_likelihood += (hits[:, time, None, None] * np.log(fraction)
                           + misses[:, time, None, None] * np.log1p(-fraction))
    # Marginalize the source's initial fraction before combining it with the
    # target likelihood. Centering cancels only a gene-specific normalizer.
    evidence = logsumexp(log_likelihood + np.log(weights)[None, :, None], axis=1)
    return evidence - evidence.max(axis=1, keepdims=True)


def forecast_conversion(zero_events, zero_depth, two_events, two_depth, rates, *,
                        baseline, strength, background, depth_cap, log_rate_sd, rate_log_evidence=None):
    """Return posterior mean converted-base fractions at zero, two and four hours.

    The baseline fraction has a beta prior and the turnover rate has a log-normal
    prior. The per-culture depth cap limits information assigned to correlated
    bases. With a finite cap the likelihood is a power likelihood.
    """
    initial, depth0, later, depth2 = [np.asarray(v, dtype=float)
                                     for v in (zero_events, zero_depth, two_events, two_depth)]
    rate = np.asarray(rates, dtype=float)
    if (initial.ndim != 2 or later.ndim != 2 or initial.shape != depth0.shape or later.shape != depth2.shape
            or len(initial) != len(later) or rate.shape != (len(initial),)
            or not all(np.isfinite(v).all() for v in (initial, depth0, later, depth2, rate))
            or np.any(initial < 0) or np.any(later < 0) or np.any(initial > depth0)
            or np.any(later > depth2) or np.any(rate < 0)):
        raise ValueError("Invalid grouped conversion counts or turnover rates")
    if (not 0 < baseline < 1 or not 0 <= background < 1 or not strength > 0
            or not depth_cap > 0 or not np.isfinite(log_rate_sd) or log_rate_sd < 0
            or not np.isfinite(strength)):
        raise ValueError("Invalid baseline, prior, background or effective depth")

    hit0, miss0 = _effective_counts(initial, depth0, depth_cap)
    hit2, miss2 = _effective_counts(later, depth2, depth_cap)
    start, retention, beta_weights, rate_weights = _quadrature(hit0, miss0, rate, baseline, strength, log_rate_sd)
    after_two = background + (start[:, :, None] - background) * retention[:, None, :]
    probability = np.clip(after_two, np.finfo(float).tiny, np.nextafter(1., 0.))
    log_weight = (np.log(beta_weights[:, None] * rate_weights[None, :])[None, :, :]
                  + hit2[:, None, None] * np.log(probability)
                  + miss2[:, None, None] * np.log1p(-probability))
    if rate_log_evidence is not None:
        evidence = np.asarray(rate_log_evidence, dtype=float)
        if evidence.shape != retention.shape or not np.isfinite(evidence).all():
            raise ValueError("Invalid independent historical rate evidence")
        log_weight += evidence[:, None, :]
    weight = np.exp(log_weight - logsumexp(log_weight, axis=(1, 2), keepdims=True))
    after_four = background + (after_two - background) * retention[:, None, :]
    return np.column_stack([(weight * fraction).sum(axis=(1, 2))
                            for fraction in (start[:, :, None], after_two, after_four)])
