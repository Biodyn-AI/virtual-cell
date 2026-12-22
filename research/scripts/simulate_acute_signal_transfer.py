"""Run the native MCF10A biochemical model on the Niepel growth-factor panel."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from fit_erk_rna_response import solve
from forecast_met_plc_transfer import kinetic_state
from vhcell.preincubation import add_ligand_bolus

LIGANDS = {
    "EGF": ("E", 6.4),
    "HGF": ("HGF", 80.0),
    "HRG": ("H", 7.5),
    "FGF-2": ("F", 17.2),
    "PDGF-BB": ("P", 24.0),
    "IGF-1": ("I", 7.65),
    "INS": ("INS", 5.81),
}


def simulate(project, tolerance):
    model = project / "models/MCF10A-TGF-augmented.xml.gz"
    raw = model.read_bytes()
    rhs, ready, weights = kinetic_state(gzip.decompress(raw).decode(), 18, tolerance)
    species_weights = {
        "pErk": weights["pERK"],
        "pAkt": weights["known_S473_AKT"],
        "pAkt_with_mono": weights["known_S473_AKT"] + weights["undetermined_mono_AKT"],
    }
    times = [0, 10, 30, 90]
    vehicle = solve(rhs, ready, times, tolerance).y[:, 1:]
    rows = []
    for ligand, (code, mass) in LIGANDS.items():
        for dose in (1, 100):
            initial = add_ligand_bolus(rhs.species, ready, code, dose / mass)
            trajectory = solve(rhs, initial, times, tolerance).y[:, 1:]
            for marker, weight in species_weights.items():
                ratio = (weight @ trajectory) / (weight @ vehicle)
                if not np.isfinite(ratio).all() or min(ratio) <= 0:
                    raise ValueError("Nonpositive native protein ratio")
                rows.extend(
                    [ligand, dose, time, marker, float(np.log2(value))]
                    for time, value in zip(times[1:], ratio)
                )
    return {
        "model_sha256": hashlib.sha256(raw).hexdigest(),
        "tolerance": tolerance,
        "rows": rows,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--tolerance", type=float, required=True)
    args = cli.parse_args()
    print(json.dumps(simulate(args.project, args.tolerance), allow_nan=False))
