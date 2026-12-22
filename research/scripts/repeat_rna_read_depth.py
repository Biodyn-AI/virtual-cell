"""Measure how sequencing depth in the early RNA libraries affects frozen forecasts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .repeat_rna_two_clock_transfer import clock_features, forecast_panel
else:
    from repeat_rna_two_clock_transfer import clock_features, forecast_panel


def thin_counts(counts, limit, rng):
    """Sample reads without replacement within each native gene, clock and culture."""
    counts = np.asarray(counts)
    if (counts.shape[-1] != 2 or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0) or np.any(counts[..., 0] > counts[..., 1]) or limit < 1):
        raise ValueError("Expected positive and total counts and a positive depth limit")
    positive, total = counts[..., 0], counts[..., 1]
    depth = np.minimum(total, limit)
    kept = positive.copy()
    reduced = total > depth
    kept[reduced] = rng.hypergeometric(positive[reduced], total[reduced] - positive[reduced], depth[reduced])
    return np.stack((kept, depth), axis=-1)


def evaluate(study, model):
    with np.load(study / "Bethesda.npz") as early, np.load(study / "issued.npz") as issued:
        counts = early["early"]
        common = np.minimum(counts[..., 1], 8).sum(axis=2).min(axis=1) >= 20
        genes, chrom, counts = early["genes"][common], early["chrom"][common], counts[common]
        primary = np.isin(genes, issued["ids"])
    with np.load(study / "held/counts.npz") as target:
        np.testing.assert_array_equal(genes, target["genes"][common])
        pooled = target["counts"][common].sum(axis=1)
    observed = primary & (pooled[:, 1] > 0)
    truth = pooled[observed, 0] / pooled[observed, 1]
    names = ("carry", "physical", "extended", "ridge")
    losses = {d: [] for d in ("full", "72", "24", "8")}
    for seed in range(32):
        rng = np.random.default_rng(2026121400 + seed)
        draw = counts
        for limit in losses:
            if limit != "full":
                draw = thin_counts(draw, int(limit), rng)
            elif seed > 0:
                # The full-depth forecast is deterministic and is shared by all seeds.
                losses[limit].append(losses[limit][0])
                continue
            predictions = [clock_features(draw)["recent"]]
            for params, arguments in ((model["exponents"], {}), (model["extended_exponents"], {"max_exponent": 5}),
                                      (model["exponents"], {"ridge": model["ridge"], "hours": 6})):
                kept, forecast = forecast_panel(genes, chrom, draw, params, **arguments)
                np.testing.assert_array_equal(kept, genes)
                predictions.append(forecast)
            losses[limit].append(np.abs(np.column_stack(predictions)[observed] - truth[:, None]))
    chromosomes, rows = np.unique(chrom[observed], return_inverse=True)
    rng = np.random.default_rng(20261214)
    draws = rng.multinomial(len(chromosomes), np.full(len(chromosomes), 1 / len(chromosomes)), 8192)
    panels = {}
    for depth, values in losses.items():
        arr = np.asarray(values)
        avg = arr.mean(axis=0)
        sums = np.zeros((len(chromosomes), len(names)))
        np.add.at(sums, rows, avg)
        bootstrap = (draws @ sums) / (draws @ np.bincount(rows))[:, None]
        panels[depth] = dict(mae=dict(zip(names, avg.mean(axis=0))),
                             seed_mae={name: arr[:, :, k].mean(axis=1).tolist() for k, name in enumerate(names)},
                             ridge_gain_over_physical=float(np.mean(avg[:, 1] - avg[:, 3])),
                             gain_interval=np.quantile(bootstrap[:, 1] - bootstrap[:, 3], [.025, .975]).tolist())
    return dict(eligible_population=len(genes), primary_observed=int(observed.sum()), chromosomes=len(chromosomes),
                roster_sha256=hashlib.sha256("\n".join(genes[observed].tolist()).encode()).hexdigest(), panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.study, json.loads(args.model.read_text()))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

