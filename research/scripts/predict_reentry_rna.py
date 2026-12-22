"""Predict bulk RNA changes during the first eight hours after fibroblast stimulation."""
import argparse
import json
from pathlib import Path

import numpy as np

from reentry_expression import read_json


def forecast(model, stimulus, gene, hours, amplitude):
    try:
        pos = model["genes"].index(gene)
    except ValueError as exc:
        raise ValueError(f"{gene} has no matched donor measurements") from exc
    panel = model["gu"][stimulus]
    recorded = np.array(panel["hours"])
    target = np.asarray(hours, dtype=float)
    if not len(target) or not np.isfinite(target).all() or min(target) < recorded[0] or max(target) > recorded[-1]:
        raise ValueError(f"Clock outside {recorded[0]:g} to {recorded[-1]:g} hours")
    if not np.isfinite(amplitude) or amplitude < 0 or amplitude > 1:
        raise ValueError("Amplitude must lie between zero and one")
    methods = panel["methods"]
    empirical = np.stack([methods[k][pos] for k in ("Fan", "Chang", "Waters")])
    weights = {"Serum": (1., 2., 1.), "EGF": (1., 1., 2.),
               "FGF": (1., 1.5, 1.5), "PDGF": (1., 1.5, 1.5)}[stimulus]
    average = np.average(empirical, axis=0, weights=weights)
    return {"gene": gene, "stimulus": stimulus, "hours": target.tolist(), "log2_amplitude_scale": amplitude,
            "empirical_log2": (amplitude*np.interp(target, recorded, average)).tolist(),
            "kinetic_log2": (amplitude*np.interp(target, recorded, methods["weighted_kinetic"][pos])).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("stimulus", choices=("EGF", "FGF", "PDGF", "Serum"))
    parser.add_argument("gene")
    parser.add_argument("--hours", nargs="+", required=True, type=float)
    parser.add_argument("--amplitude", type=float, required=True,
                        help="0.5 was the lowest-error kinetic amplitude in Gu; 1 transferred better in the WI-38 RNA-seq study.")
    args = parser.parse_args()
    try:
        print(json.dumps(forecast(read_json(args.model), args.stimulus, args.gene, args.hours, args.amplitude), indent=2))
    except ValueError as exc:
        parser.error(str(exc))
