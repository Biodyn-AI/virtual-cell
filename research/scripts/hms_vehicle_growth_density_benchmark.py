"""Freeze and score one-day-ahead MCF10A density forecasts at 48 or 72 h."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean, median

from hms_vehicle_growth import euler_lotka
from hms_vehicle_growth_density import project
from lfct_growth_model import araujo_cycles
from lineage_clock import load, save


def landmarks(record, cutoff):
    hours, counts = record["hours"], record["counts"]
    plate_hours = [h for plate in record.get("plates", {}).values() for h in plate["hours"]]
    if max([*hours, *plate_hours]) > cutoff:
        raise ValueError(f"Measurements exceed the {cutoff} h cutoff")
    if len(hours) != len(counts) or len(hours) < 2 or any(b <= a for a, b in zip(hours, hours[1:])):
        raise ValueError("Expect matching count measurements at ordered times")
    return [hours[0], counts[0]], [hours[-1], counts[-1]]


def freeze(source, target, day_one=None):
    if target not in (48, 72) or (target == 72) != (day_one is not None):
        raise ValueError("The 72 h forecast also requires the separately truncated first-day record")
    rate = euler_lotka(araujo_cycles())
    predictions = {}
    for name, record in source["recordings"].items():
        previous, last = landmarks(record, target - 24)
        if day_one is not None:
            _, previous = landmarks(day_one["recordings"][name], 24)
        predictions[name] = {"previous": previous, "last": last,
                             "predictions": project(*previous, *last, target, rate)}
    return {"target_hour": target, "unconstrained_log_rate_per_hour": rate, "recordings": predictions}


def evaluate(frozen, observed, donor_at_anchor):
    scored = {}
    for name, row in frozen["recordings"].items():
        predictions = row["predictions"].copy()
        # Other recordings can supply both their anchor and their final count.
        # The receiving future is only used below, when computing its error.
        donor_ratios = [observed[donor] / donor_at_anchor[name][donor] for donor in observed if donor != name]
        predictions["other_recordings"] = row["last"][1] * math.exp(median(map(math.log, donor_ratios)))
        absolute = {method: abs(value - observed[name]) for method, value in predictions.items()}
        if min(predictions.values()) <= 0:
            raise ValueError("A zero prediction has undefined log-count error")
        log_errors = {method: abs(math.log2(value / observed[name])) for method, value in predictions.items()}
        scored[name] = {"observed": observed[name], "predictions": predictions, "absolute_errors": absolute,
                        "absolute_log2_errors": log_errors}
    methods = next(iter(scored.values()))["predictions"]
    summary = {method: {"count_mae": mean(r["absolute_errors"][method] for r in scored.values()),
                        "log2_mae": mean(r["absolute_log2_errors"][method] for r in scored.values())}
               for method in methods}
    return {"target_hour": frozen["target_hour"], "recordings": scored, "summary": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path)
    parser.add_argument("target", type=int, choices=(48, 72))
    parser.add_argument("output", type=Path)
    parser.add_argument("--day-one", type=Path)
    args = parser.parse_args()
    frozen = freeze(load(args.prefix), args.target, load(args.day_one) if args.day_one else None)
    inputs = [args.prefix, Path(__file__), Path(__file__).with_name("hms_vehicle_growth_density.py")]
    if args.day_one:
        inputs.append(args.day_one)
    frozen["input_sha256"] = {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs}
    save(args.output, frozen)
