"""Forecast vehicle-normalized ATP in colorectal organoids from measured early or single-agent ATP."""

import argparse
import json
from math import isfinite

# Source-only coefficients from the frozen fit to HCM-SANG-0270-C20. The archived training
# assay and scripts/organoid_drug_response.py reproduce these two per-horizon coefficients.
PERSISTENCE = (0.45654356235287613, 0.39887726601743323)
PARTNERS = {"afatinib": 0.05, "gefitinib": 0.2}


def predict_future(partner, day3_ratio, baseline_ratio=1.0):
    """Use MRTX1133 (0.08 uM) with a partner at the fixed study dose."""
    if partner not in PARTNERS:
        raise ValueError(
            "The early forecast is fitted for afatinib or gefitinib with MRTX1133."
        )
    if any(not isfinite(x) or x <= 0 for x in (day3_ratio, baseline_ratio)):
        raise ValueError(
            "The log-response forecast requires finite positive ATP ratios."
        )
    change = day3_ratio / baseline_ratio
    return {
        horizon: day3_ratio * change**coefficient
        for horizon, coefficient in zip(("day6", "day9"), PERSISTENCE)
    }


def predict_combination(first_ratio, second_ratio):
    """Use dose- and time-matched monotherapy ATP fractions for Bliss and HSA."""
    if any(not isfinite(x) or x < 0 for x in (first_ratio, second_ratio)):
        raise ValueError("Monotherapy ATP ratios must be finite and at least zero.")
    return {
        "bliss": first_ratio * second_ratio,
        "highest_single_agent": min(first_ratio, second_ratio),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    early = tasks.add_parser(
        "future",
        help="Use a day-three combination ATP reading to forecast days six and nine.",
    )
    early.add_argument(
        "partner",
        choices=PARTNERS,
        help="MRTX1133 0.08 uM plus either afatinib 0.05 uM or gefitinib 0.2 uM.",
    )
    early.add_argument(
        "day3_ratio",
        type=float,
        help="Median treated ATP / median same-time vehicle ATP.",
    )
    early.add_argument(
        "--baseline-ratio",
        type=float,
        default=1.0,
        help="Baseline ratio (1.0 for a shared pretreatment vehicle measurement).",
    )
    same = tasks.add_parser(
        "combination",
        help="Estimate combination ATP from two concurrent monotherapies.",
    )
    same.add_argument("first_ratio", type=float)
    same.add_argument("second_ratio", type=float)
    args = parser.parse_args()
    try:
        output = (
            predict_future(args.partner, args.day3_ratio, args.baseline_ratio)
            if args.task == "future"
            else predict_combination(args.first_ratio, args.second_ratio)
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2, allow_nan=False))
