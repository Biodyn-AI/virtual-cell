"""Forecast a new mammary imaging field from its 24-hour count and the six Clemson reference wells."""
import argparse
import json
from pathlib import Path

import numpy as np

from fucci_division_forecast import fingerprint
from lineage_clock import load


def predict(prefix, observed, count24, requested):
    if not np.isfinite(count24) or count24 <= 0:
        raise ValueError("Enter a positive count for the 24 h field")
    clocks = observed["target_hours"]
    if not requested or any(h not in clocks for h in requested):
        raise ValueError(f"Choose registered forecast hours from {clocks}")
    names = sorted(observed["fields"])
    ratios = np.stack([np.array(observed["fields"][k]["observed"])/prefix["fields"][k]["counts"][-1] for k in names])
    ix = [clocks.index(h) for h in requested]
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError("The reference study must contain complete positive counts")
    # Use the same median on log changes as the held-well benchmark, including
    # the geometric midpoint of the two middle donor ratios for an even panel.
    ratio = np.exp2(np.median(np.log2(ratios[:,ix]), axis=0))
    return {"hours": requested, "receiving_count_24h": count24, "reference_fields": len(names),
            "reference_fold_change": ratio.tolist(), "expected_nuclei": (count24*ratio).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count-at-24", type=int, required=True)
    parser.add_argument("--hours", type=int, nargs="+", required=True)
    results = Path(__file__).resolve().parents[1] / "results"
    parser.add_argument("--prefix", type=Path, default=results/"lfct_prefix.json.gz")
    parser.add_argument("--observed", type=Path, default=results/"lfct_counts_observed.json.gz")
    args = parser.parse_args()
    observation = load(args.observed)
    if observation["prefix_sha256"] != fingerprint(args.prefix):
        parser.error("The donor study and first-day source do not match")
    try:
        print(json.dumps(predict(load(args.prefix), observation, args.count_at_24, args.hours), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
