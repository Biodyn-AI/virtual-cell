"""Predict later RNA label retention from counts at washout and two subsequent times."""

import argparse
import csv
import sys

import numpy as np

from repeat_rna_three_clock import assay_fit, check_inputs, posterior_forecast


def selected_rate_forecast(counts, rate, support, fold, step_hours, *, second_hour=None, target_hour=None):
    """Run the shared-rate posterior median with depth cap 640 and log-rate width 0.35.

    Counts are ordered as labeled and total at each time. Rates are per hour.
    Support counts how many of the two historical studies measured each rate.
    Folds group genes excluded together when fitting the assay's clearance. The
    default clock is (0, step, 2*step, 4*step). Custom hours are since washout.
    """
    counts, rate, support, fold = map(np.asarray, (counts, rate, support, fold))
    check_inputs(counts, rate, step_hours)
    if support.shape != rate.shape or not np.isin(support, [0, 1, 2]).all():
        raise ValueError("Provide the number of supporting studies (0, 1 or 2) for each gene")
    if fold.shape != rate.shape or fold.dtype.kind not in "iufUS":
        raise ValueError("Provide a numeric or text fold identifier for each gene")
    if fold.dtype.kind in "iuf" and not np.isfinite(fold).all():
        raise ValueError("Fold identifiers must be finite")

    predictions = np.empty(len(rate))
    covered = (support == 2) & (counts[:, :, 1] >= 100).all(axis=1)
    for group in np.unique(fold):
        test = fold == group
        references = covered & ~test
        if references.sum() < 20:
            raise ValueError(f"Fold {group} needs at least 20 eligible reference genes outside it")
        # A common prior rate prevents a single historical gene estimate from
        # dominating its forecast. Each gene still supplies its own three counts.
        scale, clearance, _, _ = assay_fit(counts[references], rate[references], step_hours,
                                           second_hour=second_hour)
        common_rates = np.full(test.sum(), np.median(rate[references]))
        posterior = posterior_forecast(counts[test], common_rates, step_hours, scale,
                                       clearance, width=.35, cap=640,
                                       second_hour=second_hour, target_hour=target_hour)
        predictions[test] = posterior["median"]
    return predictions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", help="NPZ with genes, rate, support, fold and a three-clock count array")
    parser.add_argument("--counts-key", default="counts", help="Name of the count array inside the NPZ")
    timing = parser.add_mutually_exclusive_group(required=True)
    timing.add_argument("--step-hours", type=float, help="Equal spacing of inputs; predict at four steps")
    timing.add_argument("--times-hours", type=float, nargs=3, metavar=("FIRST", "SECOND", "TARGET"),
                        help="First and second observation and target hours after washout; baseline is zero")
    args = parser.parse_args(argv)
    with np.load(args.packet, allow_pickle=False) as packet:
        genes = packet["genes"]
        if genes.shape != packet["rate"].shape or len(np.unique(genes)) != len(genes):
            raise ValueError("Provide a unique identifier for every input gene")
        first, second, target = args.times_hours or (args.step_hours, None, None)
        estimates = selected_rate_forecast(packet[args.counts_key], packet["rate"], packet["support"],
                                           packet["fold"], first, second_hour=second, target_hour=target)
    output = csv.writer(sys.stdout)
    output.writerow(["gene_id", "predicted_fraction"])
    output.writerows(zip(genes, estimates, strict=True))


if __name__ == "__main__":
    main()
