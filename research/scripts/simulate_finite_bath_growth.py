"""Run a native MCF10A cell with a finite extracellular volume and daily medium replacement."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

DOSES_PG = (0, 1, 2, 5, 10, 20, 30, 40, 50, 60, 80, 100, 125, 160, 200, 250, 320, 400,
            500, 640, 1000, 2000, 4000, 5000, 10000, 20000, 40000)


def replace_medium(state, external, egf, feed, fraction):
    if egf not in external or not 0 <= fraction <= 1 or not np.isfinite(feed) or feed < 0:
        raise ValueError("Invalid extracellular medium replacement")
    new = np.asarray(state, dtype=float).copy()
    new[external] *= 1. - fraction
    new[egf] += fraction * feed
    return new


def simulate(bath_nl, grade):
    import libsbml
    from fit_erk_rna_response import background, solve
    from predict_erk_gse282654 import AUDIT, AUDIT_SHA
    from score_flat90_transfer import RESULTS, ROOT, read_json, sha
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    class TimedCell(ConcentrationRHS):
        offset = 0.
        def __call__(self, seconds, state):
            return super().__call__(seconds + self.offset, state)

    source, _ = build_research_profile(background(), "flat90-pol2", RESULTS)
    document = libsbml.readSBMLFromString(source)
    model = document.getModel()
    bath = model.getCompartment("Extracellular")
    if bath.getSize() != 5.e-5 or not bath.getConstant():
        raise ValueError("Unexpected source medium volume")
    if bath_nl != 50000:
        if bath.setSize(bath_nl * 1.e-9) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError("Medium change failed")
        xml = libsbml.writeSBMLToString(document)
    else:
        xml = source
    cell = TimedCell(xml, {k: 0. for k in LIGANDS})
    external = [i for i, s in enumerate(cell.species) if model.getSpecies(s).getCompartment() == "Extracellular"]
    egf = cell.species.index("E")
    if sha(ROOT / AUDIT) != AUDIT_SHA:
        raise ValueError("Unexpected pERK ledger")
    weights = np.zeros(len(cell.species))
    for s, r in read_json(ROOT / AUDIT)["source_erk_species"].items():
        if r["activation_phosphate_ledger_weight"] == 2:
            weights[cell.species.index(s)] = model.getCompartment(r["compartment"]).getSize() * 1e9
    if not weights.any():
        raise ValueError("Empty pERK reporter")
    tol = 1.e-8 if grade == "standard" else 1.e-9
    prep = solve(cell, cell.initial_state, [0., 48 * 60.], tol).y[:, -1]
    rows = {}
    for pg in DOSES_PG:
        feed = pg * 1.56e-4
        state = replace_medium(prep, external, egf, feed, 1.)
        remaining = []
        for offset, hours in ((0, 24), (24, 24), (48, 10)):
            cell.offset = offset * 3600.
            minutes = np.arange(0., hours * 60. + 1., 5.) if offset == 48 else [0., hours * 60.]
            trajectory = solve(cell, state, minutes, tol).y
            last = trajectory[:, -1]
            remaining.append(float(last[egf]))
            if offset < 48:
                state = replace_medium(last, external, egf, feed, .8)
        e2f, rb, rbp, rbpp, ma = trajectory[[cell.species.index(s) for s in ("E2F","pRB","pRBp","pRBpp","Ma")]]
        series = {"pERK": weights @ trajectory, "E2F_gate": e2f * 10 / (10 + rb) * 200 / (200 + rbp),
                  "pRBpp_fraction": rbpp / (rb + rbp + rbpp), "cyclinA_CDK2": ma}
        if any(not np.isfinite(a).all() or min(a) < 0 for a in series.values()):
            raise ValueError("Invalid growth proxy")
        rows[pg] = {"averages": {k: float(np.trapezoid(v, minutes) / 600) for k,v in series.items()},
                    "free_egf_before_exchange_and_endpoint_nM": remaining}
    return {"source_sha256": hashlib.sha256(source.encode()).hexdigest(), "sbml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
            "bath_nL_per_cell": bath_nl, "external_species": [cell.species[i] for i in external],
            "grade": grade, "rows": rows}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bath_nl", type=int, choices=(40, 80, 2500, 50000))
    p.add_argument("grade", choices=("standard", "tight"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(simulate(args.bath_nl, args.grade), indent=2, allow_nan=False)+"\n")
