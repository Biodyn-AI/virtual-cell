"""Score sealed 48 h or 72 h count forecasts against the HMS plate measurements."""
import argparse
from hashlib import sha256
from pathlib import Path

from hms_vehicle_growth_density_benchmark import evaluate
from lineage_clock import load, save


def score(frozen_path, measurements_path):
    frozen, measurements = load(frozen_path), load(measurements_path)
    if measurements["prefix_sha256"] not in frozen["input_sha256"].values():
        raise ValueError("The measured counts and forecasts use different receiving inputs")
    target = frozen["target_hour"]
    index = measurements["target_hours"].index(target)
    records = measurements["recordings"]
    if set(records) != set(frozen["recordings"]):
        raise ValueError("Receiving recordings differ between forecasts and scores")
    observed = {key: row["observed"][index] for key, row in records.items()}
    donors = {}
    for receiver in records:
        if measurements["anchors"][receiver] != frozen["recordings"][receiver]["last"][0]:
            raise ValueError("The donor comparison uses an inconsistent landmark")
        donors[receiver] = {k: v["log_interpolated_counts_at_anchor"][receiver]
                            for k, v in records.items() if k != receiver}
    summary = evaluate(frozen, observed, donors)
    summary["sources_sha256"] = {p.name: sha256(p.read_bytes()).hexdigest() for p in (frozen_path, measurements_path)}
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("measurements", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    save(args.output, score(args.predictions, args.measurements))
