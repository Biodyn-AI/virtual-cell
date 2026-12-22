"""Paired experimental references and uncertainty for the time-doubling forecast."""
import numpy as np
from scipy.stats import beta, binom


def resample_gains(losses, nominee, units, draws, seed):
    """Share sampled genes or chromosomes across sites and reselect each site's rival."""
    masks = [np.ones(len(units), dtype=bool) for _ in losses]
    values, _ = resample_measured_gains(losses, nominee, units, masks, draws, seed)
    return values


def resample_measured_gains(losses, nominee, units, masks, draws, seed):
    """Use shared chromosome draws with a separate observed-gene denominator per lab."""
    if len(losses) != len(masks) or not losses or draws <= 0:
        raise ValueError("Expected losses and an observation mask for each site")
    units = np.asarray(units)
    masks = [np.asarray(mask, dtype=bool) for mask in masks]
    if any(mask.shape != units.shape or not mask.any() for mask in masks):
        raise ValueError("Each laboratory needs at least one measured gene")
    active = np.logical_or.reduce(masks)
    blocks, groups = np.unique(units[active], return_inverse=True)
    totals, sizes = [], []
    for matrix, mask in zip(losses, masks):
        if matrix.ndim != 2 or len(matrix) != len(units) or matrix.shape[1] < 2:
            raise ValueError("Loss matrix differs from the physical roster")
        observed = matrix[mask]
        if not np.isfinite(observed).all():
            raise ValueError("Nonfinite loss for a gene marked as measured")
        local_groups = groups[mask[active]]
        residuals = np.delete(observed - observed[:, [nominee]], nominee, axis=1)
        sums = np.zeros((len(blocks), residuals.shape[1]))
        np.add.at(sums, local_groups, residuals)
        totals.append(sums)
        sizes.append(np.bincount(local_groups, minlength=len(blocks)))
    rng = np.random.default_rng(seed)
    probabilities = np.full(len(blocks), 1 / len(blocks))
    samples = np.empty((draws, len(losses)))
    completed = rejected = 0
    while completed < draws:
        batch = min(128, draws-completed)
        weights = rng.multinomial(len(blocks), probabilities, size=batch).astype(float)
        denominators = weights @ np.column_stack(sizes)
        # When sites measured disjoint chromosomes a rare draw can miss a whole
        # site. Report how many draws were replaced so this conditioning is visible.
        valid = np.all(denominators > 0, axis=1)
        n = int(valid.sum())
        for site, sums in enumerate(totals):
            samples[completed:completed+n, site] = (
                (weights[valid] @ sums).min(axis=1) / denominators[valid, site]
            )
        completed += n
        rejected += batch - n
    return samples, rejected


def summarize_gains(gains, alpha):
    """Include finite Monte Carlo uncertainty when estimating a very low quantile."""
    draws = len(gains)
    nonpositive = int(np.sum(gains <= 0))
    # This order statistic lies below the population alpha quantile with at
    # least 95% probability under independent Monte Carlo resamples.
    rank = int(binom.ppf(0.05, draws, alpha))
    lower = float(np.partition(gains, rank-1)[rank-1]) if rank else None
    upper_p = 1.0 if nonpositive == draws else float(beta.ppf(.95, nonpositive+1, draws-nonpositive))
    return dict(draws=draws, central_95=np.quantile(gains, [.025, .975]).tolist(),
                nonpositive=nonpositive, nonpositive_probability_upper_95=upper_p,
                adjusted_alpha=alpha, adjusted_quantile=float(np.quantile(gains, alpha)),
                adjusted_lower_with_mc_uncertainty=lower)


def sister_scores(observations, forecasts, names):
    total = observations.sum(axis=1)
    rows = []
    for column in range(observations.shape[1]):
        target = observations[:, column]
        sisters = total - target
        use = (target[:, 0] > 0) & (sisters[:, 0] > 0)
        if not use.any():
            rows.append(dict(genes=0))
            continue
        measured = target[use, 1] / target[use, 0]
        ref = sisters[use, 1] / sisters[use, 0]
        mae = np.abs(forecasts[use] - measured[:, None]).mean(axis=0)
        rows.append(dict(genes=int(use.sum()), sister_mae=float(np.abs(ref-measured).mean()),
                         model_mae=dict(zip(names, mae.tolist()))))
    return rows
