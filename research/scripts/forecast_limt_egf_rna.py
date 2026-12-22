"""Freeze full-cell and Gross donor RNA predictions at the LIMT experiment's 16-hour preparation."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from fit_erk_rna_response import background, solve
from forecast_osm_egf_convergence import COMBINED, shared_stock
from forecast_osm_stat3_rna import FORECAST, MINUTES
from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

TIMES = [0,20,40,60,120,240,480]
OUT = RESULTS / "limt_egf_rna_forecast.json.gz"


def freeze():
    require(sha(COMBINED) == "8d25c7569d860da47caa2156287e5086ad52e8d61ad04c34b7bf91096a6028a0", "Changed two-ligand donor")
    donor = read_json(COMBINED)
    require(sha(FORECAST) == donor["osm_sha256"], "Changed half-times")
    osm = read_json(FORECAST)
    model, _ = build_research_profile(background(), "flat90-pol2", RESULTS)
    cell = ConcentrationRHS(model, dict.fromkeys(LIGANDS, 0.))
    genes = sorted(donor["genes"])
    indices = [cell.species.index("m_" + gene) for gene in genes]
    native = {}
    for name, tolerance in (("standard", 1e-8), ("tight", 1e-9)):
        prep = solve(cell, cell.initial_state, [0, 16*60], tolerance).y[:, -1]
        treated = solve(cell, add_ligand_bolus(cell.species, prep, "E", 1.56), TIMES, tolerance).y
        require(treated[indices].min() > 0, "Nonpositive RNA at registered clock")
        native[name] = np.log2(treated[indices] / treated[indices, :1])
    difference = float(abs(native["standard"] - native["tight"]).max())
    require(difference < .0005, "Native RNA failed convergence")
    output = {}
    zero = np.zeros(len(MINUTES))
    for i, gene in enumerate(genes):
        r = donor["genes"][gene]
        half = osm["genes"][gene]["half_minutes"]
        kinase = np.array(donor["measured_erk_driver"]) * r["EGF_gain"]
        output[gene] = dict(native=native["tight"][i].tolist(),
                            pERK=np.log2(shared_stock(half, MINUTES, zero, kinase, TIMES)).tolist(),
                            sustained=np.log2(shared_stock(half, MINUTES, zero, zero + r["EGF_sustained_gain"], TIMES)).tolist())
    return dict(minutes=TIMES, genes=output, historical=donor["historical"], conditioning_minutes=16*60,
                egf_nM=1.56, model_sha256=sha256(model.encode()).hexdigest(), native_states=len(cell.species),
                max_log2_difference=difference, donor_sha256=sha(COMBINED), script_sha256=sha(Path(__file__)),
                plan_sha256=sha(ROOT/"docs/EGF_LIMT_RNA_PLAN.md"))


if __name__ == "__main__":
    save(OUT, freeze())
