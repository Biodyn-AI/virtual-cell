"""Simulate the paired EGF/insulin treatments in the Stern dual-reporter study."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from fit_erk_rna_response import solve
from forecast_met_plc_transfer import kinetic_state
from vhcell.preincubation import add_ligand_bolus


def simulate(project, tolerance):
    payload = (project / "models/MCF10A-TGF-augmented.xml.gz").read_bytes()
    rhs, ready, weights = kinetic_state(
        gzip.decompress(payload).decode(), 24, tolerance
    )
    weights["AKT_inclusive"] = (
        weights["known_S473_AKT"] + weights["undetermined_mono_AKT"]
    )
    metrics = ("pERK", "known_S473_AKT", "AKT_inclusive")
    times = [0, 15, 30, 60, 90, 120, 180, 240, 360]
    conditions = {}
    for label, egf, insulin in (
        ("vehicle", 0, 0),
        ("high", 20, 10000),
        ("low", 2, 1000),
    ):
        state = add_ligand_bolus(rhs.species, ready, "E", egf / 6.4)
        state = add_ligand_bolus(rhs.species, state, "INS", insulin / 5.81)
        solution = solve(rhs, state, times, tolerance)
        conditions[label] = {m: (weights[m] @ solution.y).tolist() for m in metrics}
    return dict(
        conditions=conditions,
        times=times,
        tolerance=tolerance,
        model_sha256=hashlib.sha256(payload).hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--tolerance", type=float, required=True)
    args = cli.parse_args()
    print(json.dumps(simulate(args.project, args.tolerance), allow_nan=False))
