"""Predict the 24-hour phosphorylated RB response to an EGF and insulin/IGF-1 combination."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from simulate_finite_bath_growth import DOSES_PG


def shared_scale(values, native_egf, receiving_egf):
    delta = native_egf[1] - native_egf[0]
    if abs(delta) < 1.e-12:
        raise ValueError("No resolvable RB dose response")
    return receiving_egf[0] + (np.asarray(values) - native_egf[0]) / delta * (receiving_egf[1] - receiving_egf[0])


def simulate(withdrawal_hours, ligand):
    from fit_hgf_signal_availability import preparation, trajectory
    from vhcell.preincubation import add_ligand_bolus

    cell, prepared, _, digest = preparation(1.e-9, withdrawal_hours)
    # Convert nominal medium ng/mL to nM using molecular masses in kilodaltons.
    if ligand in ("insulin", "IGF1"):
        species, nm = ("INS", 10000 / 5.808) if ligand == "insulin" else ("I", 100 / 7.649)
        prepared = add_ligand_bolus(cell.species, prepared, species, nm)
    sample_minutes = np.arange(0., 1441., 10.)
    rb_indices = [cell.species.index(s) for s in ("pRB", "pRBp", "pRBpp")]
    rows = {}
    for pg in DOSES_PG:
        receipt = trajectory(cell, prepared, "E", pg * 1.56e-4, sample_minutes, 1.e-9)
        all_rb = receipt[rb_indices]
        fraction = all_rb[2] / all_rb.sum(axis=0)
        if not np.isfinite(fraction).all() or min(fraction) < 0 or max(fraction) > 1:
            raise ValueError("Invalid RB occupancy")
        rows[pg] = {"endpoint": float(fraction[-1]), "average": float(np.trapezoid(fraction, sample_minutes) / 1440)}
    return {"sha256_model": digest, "sha256_simulator": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "preparation_hours": withdrawal_hours, "second_ligand": ligand, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hours", choices=(18, 48), type=int)
    parser.add_argument("ligand", choices=("none", "insulin", "IGF1"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(simulate(args.hours, args.ligand), indent=2, allow_nan=False) + "\n")
