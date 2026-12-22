"""Alter endogenous RB turnover rates and evaluate the resulting full human-cell trajectories."""
import argparse
import gzip
import hashlib
import json
from math import log
from pathlib import Path

import numpy as np

from rb_phase import RB, CELL_CYCLE, exchange


def kinetics(variant, free):
    if variant not in ("measured", "free_only", "bound_only"):
        raise ValueError("Unknown turnover intervention")
    new = dict(free)
    if variant != "bound_only":
        slow, fast = (log(2) / (h * 3600.) for h in (37.3, 6.4))
        new.update(k322=fast, k327=fast, k328=slow)
    bound = {} if variant == "free_only" else {"pRBc1":"k322", "pRBc2":"k327"}
    return new, bound


def native_source(variant):
    import libsbml
    from fit_erk_rna_response import background
    from score_flat90_transfer import RESULTS
    from vhcell.rna_regulation_profiles import build_research_profile

    original, _ = build_research_profile(background(), "flat90-pol2", RESULTS)
    d = libsbml.readSBMLFromString(original)
    m = d.getModel()
    raw = {k:m.getParameter(k).getValue() for k in ("k322","k327","k328")}
    new, bound = kinetics(variant, raw)
    for k,v in new.items():
        if m.getParameter(k).setValue(v) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError("Unable to set native RB turnover")
    for species, key in bound.items():
        r = m.createReaction()
        r.setId("RBturn_" + species)
        r.setReversible(False)
        if r.getLevel() == 3 and r.getVersion() == 1:
            r.setFast(False)
        for ref, molecule in ((r.createReactant(), species), (r.createProduct(), "E2F")):
            ref.setSpecies(molecule)
            ref.setStoichiometry(1)
            ref.setConstant(True)
        law = r.createKineticLaw()
        law.setMath(libsbml.parseL3Formula(f"{key} * {species} * Nucleus"))
    return libsbml.writeSBMLToString(d), {"baseline_sha256":hashlib.sha256(original.encode()).hexdigest(),
                                           "variant":variant,"free_per_second":new,"bound_reactions":bound}


def simulate(variant, protocol, tol=1.e-9):
    from fit_erk_rna_response import solve
    from fit_hgf_signal_availability import FIT, HGF_MASS
    from score_flat90_transfer import read_json
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    from vhcell.preincubation import add_ligand_bolus
    xml, info = native_source(variant)
    cell = ConcentrationRHS(xml, {k:0. for k in LIGANDS})
    full = {"E":3.12, "INS":10000/5.808}
    idx = [cell.species.index(s) for s in RB + CELL_CYCLE]

    def feed(s, ligands):
        fresh = exchange(cell, s)
        for k,c in ligands.items():
            fresh = add_ligand_bolus(cell.species, fresh, k, c)
        return fresh

    x = solve(cell, feed(cell.initial_state, full), [0., 2880.], tol).y[:, -1]
    if protocol == "gross":
        x = solve(cell, feed(x, {}), [0., 1080.], tol).y[:, -1]
        arms = {"vehicle":{}, "EGF":{"E":1.56}, "HGF":{"HGF":40 * read_json(FIT)["fraction"] / HGF_MASS}}
    else:
        arms = {"vehicle":{}, "IGF1":{"I":100/7.649}, "EGF":{"E":3.12}, "full":full}
    hours = np.arange(0.,72.5,.5)
    rows = {}
    for arm, medium in arms.items():
        s = solve(cell, feed(x, medium), hours * 60, tol).y
        rows[arm] = dict(zip(RB + CELL_CYCLE, s[idx].tolist()))
        if protocol == "worster_min" and arm in ("full","vehicle"):
            ix = 96
            extend = solve(cell, feed(s[:,ix], full), hours[:49] * 60, tol).y
            name = "release" if arm == "vehicle" else "refreshed_control"
            rows[name] = dict(zip(RB + CELL_CYCLE, np.c_[s[idx,:ix+1],extend[idx,1:]].tolist()))
    return {**info, "protocol":protocol, "sbml_sha256":hashlib.sha256(xml.encode()).hexdigest(),
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "hours":hours.tolist(), "curves":rows, "rtol":tol}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=("measured", "free_only", "bound_only"))
    p.add_argument("protocol", choices=("worster_min","gross"))
    p.add_argument("output", type=Path)
    p.add_argument("--rtol", type=float, default=1.e-9)
    args = p.parse_args()
    run = simulate(args.variant, args.protocol, args.rtol)
    args.output.write_bytes(gzip.compress(json.dumps(run, sort_keys=True, allow_nan=False).encode(), mtime=0))
