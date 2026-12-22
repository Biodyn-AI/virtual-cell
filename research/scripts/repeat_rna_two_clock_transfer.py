"""Transfer RNA retention over a second interval of the same duration."""

import numpy as np


def clock_features(counts):
    """Estimate early fractions and their precision across biological cultures.

    Counts have dimensions gene, time, culture, and (positive reads, total reads).
    The receiving assay supplies both early clocks. Its late measurements never
    enter the population estimates used for shrinkage.
    """
    counts = np.asarray(counts)
    if (counts.ndim != 4 or counts.shape[1] != 2 or counts.shape[2] < 2 or
            counts.shape[-1] != 2 or len(counts) == 0 or
            not np.issubdtype(counts.dtype, np.integer) or (counts < 0).any() or
            (counts[..., 0] > counts[..., 1]).any() or
            (counts[..., 1].sum(axis=2) == 0).any()):
        raise ValueError("Expected two observed clocks with valid integer read counts")
    positive, depth = counts[..., 0], counts[..., 1]
    pooled_depth = depth.sum(axis=2)
    fraction = (positive.sum(axis=2) + .5) / (pooled_depth + 1)
    weights = depth / pooled_depth[:, :, None]
    local = np.divide(positive, depth, out=np.zeros_like(weights), where=depth > 0)
    raw_mean = (weights * local).sum(axis=2)
    squared_weight = (weights**2).sum(axis=2)
    variation = (weights * (local - raw_mean[:, :, None])**2).sum(axis=2)
    between = np.divide(squared_weight * variation, 1 - squared_weight,
                        out=np.zeros_like(variation), where=squared_weight < 1)
    binomial = fraction * (1 - fraction) / (pooled_depth + 1)
    clock_variance = np.maximum(between, binomial) / fraction**2
    # Distinct harvests are treated as independent across the two clocks.
    log_variance = clock_variance.sum(axis=1)
    ratio = np.log(fraction[:, 1] / fraction[:, 0])
    center = np.median(ratio)
    observed_spread = (1.4826 * np.median(np.abs(ratio - center)))**2
    intrinsic = max(0., observed_spread - np.median(log_variance))
    weight = intrinsic / (intrinsic + log_variance)
    return dict(initial=fraction[:, 0], recent=fraction[:, 1], log_ratio=ratio,
                log_ratio_variance=log_variance, reliability=weight,
                shrunk_log_ratio=center + weight * (ratio - center),
                initial_depth=np.log1p(pooled_depth[:, 0]), recent_depth=np.log1p(pooled_depth[:, 1]),
                initial_spread=np.sqrt(between[:, 0]), recent_spread=np.sqrt(between[:, 1]),
                median_initial=np.full(len(ratio), np.median(fraction[:, 0])),
                median_recent=np.full(len(ratio), np.median(fraction[:, 1])))


def project(recent, log_ratio, exponent):
    """Continue a capped fraction of the early log decline into the next interval."""
    return recent * np.exp(exponent * np.minimum(log_ratio, 0.))


def fit_exponent(sources, *, max_exponent=1.5):
    """Pick the exponent giving lowest equally weighted source-study mean MAE."""
    if not sources:
        raise ValueError("At least one training study is required")
    if max_exponent not in (1.5, 5):
        raise ValueError("Expected the original or extended calibration range")
    grid = np.arange(round(max_exponent * 20) + 1) * .05
    errors = np.zeros(len(grid))
    for features, outcome in sources:
        estimates = project(features["recent"][:, None], features["shrunk_log_ratio"][:, None], grid)
        errors += np.abs(estimates - np.asarray(outcome)[:, None]).mean(axis=0)
    return float(grid[np.argmin(errors)])


def forecast_panel(genes, chromosomes, counts, exponents, *, ridge=None, hours=None, max_exponent=1.5):
    """Predict the pooled read fraction one equally spaced interval beyond the input."""
    genes, chromosomes, counts = map(np.asarray, (genes, chromosomes, counts))
    if (genes.ndim != 1 or chromosomes.shape != genes.shape or
            len(np.unique(genes)) != len(genes) or not np.issubdtype(chromosomes.dtype, np.integer)
            or not np.all((chromosomes >= 1) & (chromosomes <= 24))):
        raise ValueError("Expected unique genes with one canonical chromosome per gene")
    if (counts.ndim != 4 or counts.shape[:2] != (len(genes), 2) or counts.shape[-1] != 2 or
            counts.shape[2] < 2 or not np.issubdtype(counts.dtype, np.integer) or
            np.any(counts < 0) or np.any(counts[..., 0] > counts[..., 1])):
        raise ValueError("Expected valid positive and total counts in two early clocks")
    depth = counts[..., 1]
    keep = (depth.min(axis=(1, 2)) >= 3) & (depth.sum(axis=2).min(axis=1) >= 20)
    if not keep.any():
        return genes[keep], np.empty(0)
    fitted = np.asarray([exponents["0"], exponents["1"]], dtype=float)
    if max_exponent not in (1.5, 5) or not np.all(np.isfinite(fitted) & (fitted >= 0) & (fitted <= max_exponent)):
        raise ValueError("Calibration exponent is outside the registered range")
    features = clock_features(counts[keep])
    parity = chromosomes[keep] % 2
    predicted = project(features["recent"], features["shrunk_log_ratio"], fitted[parity])
    if ridge is not None:
        if hours is None or not np.isfinite(hours) or hours <= 0:
            raise ValueError("The ridge correction requires positive hours between early clocks")
        features["hours"] = np.full(len(predicted), hours)
        # Coefficients are expressed in the original feature units. Each set
        # was fitted on donor chromosomes opposite to those being predicted.
        for fold in (0, 1):
            fit = ridge[str(fold)]
            rows = parity == fold
            correction = np.full(rows.sum(), float(fit["intercept"]))
            for name, weight in fit["weights"].items():
                correction += features[name][rows] * weight
            predicted[rows] += correction
        predicted = np.clip(predicted, 0, 1)
    return genes[keep], predicted


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path, help="NPZ with genes, chrom and early counts")
    parser.add_argument("output", type=Path, help="Output NPZ with genes and predicted fractions")
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1]
                        / "models/rna_two_clock_retention/model.json")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--ridge", action="store_true", help="Apply the donor-trained ridge residual")
    variants.add_argument("--extended", action="store_true", help="Use the separately fitted extended decay range")
    parser.add_argument("--hours", type=float, help="Hours between early clocks, overriding NPZ hours")
    args = parser.parse_args()
    model = json.loads(args.model.read_text())
    with np.load(args.earlier, allow_pickle=False) as panel:
        hours = args.hours
        if hours is None and "hours" in panel:
            hours = float(panel["hours"].item())
        identifiers, estimates = forecast_panel(panel["genes"], panel["chrom"], panel["early"],
                                               model["extended_exponents" if args.extended else "exponents"], hours=hours,
                                               max_exponent=5 if args.extended else 1.5,
                                               ridge=model["ridge"] if args.ridge else None)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, genes=identifiers, predicted_positive_fraction=estimates)
