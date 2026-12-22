"""Forecast Worster's separate 48-hour control assay after two starting-media histories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from simulate_rb_costimulation import shared_scale


def forecast(folder):
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation
    from vhcell.preincubation import add_ligand_bolus

    cell, deprived, _, fingerprint = preparation(1.e-9, 48)
    growth = add_ligand_bolus(cell.species, cell.initial_state, "E", 3.12)
    growth = add_ligand_bolus(cell.species, growth, "INS", 10000 / 5.808)
    fed = solve(cell, growth, [0., 2880.], 1.e-9).y[:, -1].copy()
    outside = [cell.species.index(s) for s in ("L", "E", "H", "HGF", "P", "F", "I", "INS")]
    fed[outside] = 0.
    idx = [cell.species.index(s) for s in ("pRB", "pRBp", "pRBpp")]
    reference_path = folder / "worster_prb_observations.json"
    before = json.loads(reference_path.read_text())["percent_pRb_positive"]
    measured = np.array([before["none"][0], before["IGF1"][0], before["none"][-1]])
    methods = {"measured_24h_persistence": measured.tolist(), "vehicle_for_IGF1": measured[[0,0,2]].tolist()}
    raw = {}
    for prep, initial in (("growth_medium", fed), ("deprived", deprived)):
        fractions = []
        for name, concentration in (("E", 0.), ("I", 100 / 7.649), ("E", 3.12)):
            s = add_ligand_bolus(cell.species, initial, name, concentration)
            rb = solve(cell, s, [0., 1440., 2880.], 1.e-9).y[idx, 1:]
            fractions.append(rb[-1] / rb.sum(axis=0))
        fractions = np.array(fractions)
        native = shared_scale(fractions, fractions[[0,-1],0], measured[[0,-1]])
        methods[prep + "_48h"] = native[:,1].tolist()
        methods[prep + "_24h_persistence"] = native[:,0].tolist()
        methods[prep + "_change_from_measured_24h"] = (measured + native[:,1] - native[:,0]).tolist()
        raw[prep] = fractions.tolist()
    return {"arms": ["vehicle", "IGF1", "EGF"], "predicted_percent": methods, "native_rb_fractions": raw,
            "model_sha256": fingerprint, "measured_24h_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(forecast(args.folder), indent=2, allow_nan=False) + "\n")
