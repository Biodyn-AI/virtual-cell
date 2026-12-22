"""Forecast relative bulk fibroblast RNA from the first day after refeeding."""
import argparse
import json

import numpy as np

from reentry_second_day import forecasts


def predict(asynchronous, first_day, hours):
    observed = np.array(first_day, dtype=float)
    future = np.array(hours, dtype=float)
    if observed.shape != (5,) or not np.isfinite(observed).all() or not np.isfinite(asynchronous) or observed[0] != 0.:
        raise ValueError("Supply finite log2 changes from the 0 h baseline, starting with zero")
    if future.ndim != 1 or not len(future) or not np.isfinite(future).all() or min(future) < 24 or max(future) > 48:
        raise ValueError("Forecast clocks must be within 24 to 48 hours")
    trajectories = forecasts(np.arange(5)*6., observed[None, :], np.array([asynchronous]), future)
    names = {"return_6h": "relax_6", "return_12h": "relax_12",
             "anchored_18h_cycle": "anchored_18_0.2_4", "unanchored_24h_cycle": "wave_24_0.2_1"}
    return {"hours": future.tolist(), **{label: trajectories[key][0].tolist() for label, key in names.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asynchronous", type=float, required=True, help="Cycling control RNA, log2 relative to the quiescent culture")
    parser.add_argument("--first-day", nargs=5, type=float, required=True, metavar=("H0", "H6", "H12", "H18", "H24"))
    parser.add_argument("--hours", nargs="+", type=float, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(predict(args.asynchronous, args.first_day, args.hours), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
