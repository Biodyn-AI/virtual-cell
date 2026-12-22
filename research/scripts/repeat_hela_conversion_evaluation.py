"""Evaluate six-hour RNA base-conversion forecasts using the registered sampling units."""

from itertools import product

import numpy as np


ALPHA = 0.05 / (76 * 77)


def aggregate_counts(counts):
    """Pool covered bases from the selected cultures. Zero coverage is unmeasured."""
    counts = np.asarray(counts)
    if counts.ndim != 3 or counts.shape[-1] != 4 or (counts < 0).any():
        raise ValueError("Invalid native count array")
    covered, converted = counts[:, :, 1], counts[:, :, 2]
    if (converted > covered).any():
        raise ValueError("Conversions exceed coverage")
    denominator = covered.sum(axis=1)
    return np.divide(converted.sum(axis=1), denominator,
                     out=np.full(len(counts), np.nan), where=denominator > 0)


def mean_ranks(mae):
    """Competition ranking gives tied losses the same best occupied rank."""
    mae = np.asarray(mae)
    return [int(1 + np.sum(mae < value)) for value in mae]


def bounded_comparisons(truth, forecasts, names, index, chromosomes, alpha=ALPHA):
    """One-sided Hoeffding bounds conditional on the fixed forecast values.

    A pair's absolute-error difference lies between minus and plus its forecast
    separation. Treat a chromosome as a single draw for the block sensitivity.
    """
    separation = np.abs(forecasts - forecasts[:, [index]])
    loss = np.abs(forecasts - truth[:, None])
    gain = (loss - loss[:, [index]]).mean(axis=0)
    unique_blocks, blocks = np.unique(chromosomes, return_inverse=True)
    by_block = np.zeros((len(unique_blocks), len(names)))
    np.add.at(by_block, blocks, separation)
    multiplier = np.sqrt(2 * np.log(1 / alpha)) / len(truth)
    by_gene_lower = gain - multiplier * np.linalg.norm(separation, axis=0)
    by_block_lower = gain - multiplier * np.linalg.norm(by_block, axis=0)
    return {name: {"gain": float(gain[j]), "gene_lower": float(by_gene_lower[j]),
                   "chromosome_lower": float(by_block_lower[j])}
            for j, name in enumerate(names) if j != index}


def common_bootstrap(truths, forecasts, index, draws, seed, alpha=ALPHA):
    """Resample the same genes at both sites and reselect each site's best rival."""
    genes = len(truths[0])
    if not genes or len(truths) != 2 or any(len(y) != genes for y in truths):
        raise ValueError("The common panel requires two aligned, nonempty assays")
    gaps = []
    for truth, values in zip(truths, forecasts, strict=True):
        if values.shape[0] != genes or not np.isfinite(truth).all():
            raise ValueError("Missing or misaligned shared genes")
        loss = np.abs(values - truth[:, None])
        gaps.append(np.delete(loss - loss[:, [index]], index, axis=1))
    rival_count = gaps[0].shape[1]
    stacked = np.column_stack(gaps)
    rng = np.random.default_rng(seed)
    probs = np.full(genes, 1 / genes)
    site_minima = np.zeros((draws, 2))
    for start in range(0, draws, 64):
        stop = min(start + 64, draws)
        weights = rng.multinomial(genes, probs, size=stop - start).astype(float)
        resampled = (weights @ stacked).reshape(-1, 2, rival_count) / genes
        site_minima[start:stop] = resampled.min(axis=2)

    def interval(samples, estimate):
        return {"estimate": float(estimate), "ordinary": np.quantile(samples, [.025, .975]).tolist(),
                "family_lower": float(np.quantile(samples, alpha, method="lower"))}

    estimates = [g.mean(axis=0).min() for g in gaps]
    return {"genes": genes, "draws": draws, "seed": seed,
            "sites": [interval(site_minima[:, j], v) for j, v in enumerate(estimates)],
            "joint_minimum": interval(site_minima.min(axis=1), min(estimates))}


def culture_resamples(counts, forecasts, names, index):
    """Enumerate all ordered resamples from Basel's three physical cultures."""
    if counts.shape[1] != 3:
        raise ValueError("Expected three physical cultures")
    resamples = {}
    opponents = np.arange(len(names)) != index
    for sample in product(range(3), repeat=3):
        truth = aggregate_counts(counts[:, sample])
        mask = np.isfinite(truth)
        if not mask.any():
            raise ValueError("Empty culture resample")
        mae = np.abs(forecasts[mask] - truth[mask, None]).mean(axis=0)
        best = mae[opponents].min()
        resamples["/".join(map(str, sample))] = {
            "genes": int(mask.sum()), "mae": mae.tolist(), "rank": mean_ranks(mae)[index],
            "gain_over_best": float(best - mae[index]),
            "strongest_competitors": [n for j, n in enumerate(names) if opponents[j] and mae[j] == best],
        }
    return resamples
