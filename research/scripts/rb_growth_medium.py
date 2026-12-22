"""Repeat the Worster pRb test after changing from a growth-factor-containing medium."""
import argparse
import json
from pathlib import Path

import numpy as np

from score_rb_costimulation import assess
from simulate_rb_costimulation import shared_scale


def simulate():
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import preparation
    from vhcell.preincubation import add_ligand_bolus

    cell, _, _, digest = preparation(1.e-9, 1)
    state = add_ligand_bolus(cell.species, cell.initial_state, "E", 20 * .156)
    state = add_ligand_bolus(cell.species, state, "INS", 10000 / 5.808)
    before = solve(cell, state, [0., 48 * 60.], 1.e-9).y[:, -1].copy()
    external = ["L", "E", "H", "HGF", "P", "F", "I", "INS"]
    before[[cell.species.index(s) for s in external]] = 0.
    indices = [cell.species.index(s) for s in ("pRB", "pRBp", "pRBpp")]
    doses = [0, 500, 2000, 20000]
    rows = {}
    for arm in ("none", "insulin", "IGF1"):
        start = before.copy()
        if arm == "insulin":
            start = add_ligand_bolus(cell.species, start, "INS", 10000 / 5.808)
        if arm == "IGF1":
            start = add_ligand_bolus(cell.species, start, "I", 100 / 7.649)
        fractions = []
        for pg in doses:
            state = add_ligand_bolus(cell.species, start, "E", pg * 1.56e-4)
            rb = solve(cell, state, [0., 1440.], 1.e-9).y[indices, -1]
            fraction = rb[-1] / rb.sum()
            if not 0 <= fraction <= 1:
                raise ValueError("RB fraction outside physical range")
            fractions.append(float(fraction))
        rows[arm] = fractions
    return {"model_sha256": digest, "doses_pg_ml": doses, "rb_fraction": rows, "medium_exchange_species": external}


def score(run, observations):
    if run["doses_pg_ml"] != observations["doses_pg_ml"]:
        raise ValueError("Measurement grid differs")
    rb = {k: np.array(v) for k, v in run["rb_fraction"].items()}
    measured = observations["percent_pRb_positive"]
    endpoints = np.array(measured["none"])[[0,-1]]
    curves = {k: shared_scale(v, rb["none"][[0,-1]], endpoints) for k,v in rb.items()}
    return assess({"direct_medium_shift": curves}, np.array(run["doses_pg_ml"]), measured)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--observations", type=Path, required=True)
    args = parser.parse_args()
    run = simulate()
    run.update(score(run, json.loads(args.observations.read_text())))
    args.output.write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
