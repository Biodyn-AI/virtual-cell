"""Predict control counts in a new MCF10A recording at 48 or 72 h after vehicle addition."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from hms_vehicle_growth import euler_lotka, interpolate_log
from hms_vehicle_growth_density import project
from lfct_growth_model import araujo_cycles
from lineage_clock import load


def predict(previous, last, target, peers, results):
    if target not in (48, 72) or previous[0] < 0 or last[0] > target - 24:
        raise ValueError("Use a 48 h or 72 h target and observations at or before its preceding day")
    forecasts = project(*previous, *last, target, euler_lotka(araujo_cycles()))
    if target == 48:
        donors = load(results / "lfct_counts_observed.json.gz")["fields"].values()
        changes = []
        for donor in donors:
            start, end = interpolate_log([last[0], target], donor["hours"], donor["counts"])
            changes.append(end - start)
        # Average the observed day-one and external day-two rates on the log scale.
        own_change = math.log(forecasts["recent_exponential"] / last[1])
        forecasts["external_and_recent"] = last[1] * math.exp((median(changes) + own_change) / 2)
    if peers:
        if any(not math.isfinite(value) or value <= 0 for pair in peers for value in pair):
            raise ValueError("Each peer must have positive counts at the receiving anchor and target")
        growth = median(math.log(end / start) for start, end in peers)
        forecasts["matched_peers"] = last[1] * math.exp(growth)
    return forecasts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=float, nargs=2, metavar=("HOUR", "COUNT"), required=True)
    parser.add_argument("--last", type=float, nargs=2, metavar=("HOUR", "COUNT"), required=True)
    parser.add_argument("--target", type=int, choices=(48, 72), required=True)
    parser.add_argument("--peer-counts", type=float, nargs=2, metavar=("AT_LAST_HOUR", "AT_TARGET"),
                        action="append", default=[], help="One completed independent recording per pair")
    args = parser.parse_args()
    try:
        forecasts = predict(args.previous, args.last, args.target, args.peer_counts,
                            Path(__file__).resolve().parents[1] / "results")
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(forecasts, indent=2, allow_nan=False))
