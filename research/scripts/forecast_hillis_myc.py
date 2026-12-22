"""Freeze 24-hour total MYC for the actual Hillis medium and unresolved vehicle harvest clock."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from score_flat90_transfer import ROOT, RESULTS, require, save, sha

CLOCKS = [0, 5, 1440, 2880]


def denominator_sensitivity(egf, mock):
    require(len(egf) == len(mock) == len(CLOCKS) and min(mock) > 0 and np.isfinite(egf).all()
            and np.isfinite(mock).all(), "Incomplete MYC amounts or invalid mock denominator")
    return {str(t): float(egf[2]/stock) for t, stock in zip(CLOCKS, mock)}


def simulate(grade):
    import libsbml
    from fit_erk_rna_response import background, solve
    from simulate_egfr_kinase_block import protein_weights
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS
    xml, _ = build_research_profile(background(), "flat90-pol2", RESULTS)
    cell = ConcentrationRHS(xml, {g: 1722. if g == "INS" else 0. for g in LIGANDS})
    doc = libsbml.readSBMLFromString(xml)
    weights, contributors = protein_weights(doc.getModel(), cell.species)
    tolerance = 1e-9 if grade == "tight" else 1e-8
    hours = [12, 18, 24]
    prepared = solve(cell, cell.initial_state, [0, *[60*h for h in hours]], tolerance)
    runs = {}
    for i, h in enumerate(hours, start=1):
        arms = {}
        for key, dose in (("mock", 0.), ("EGF", 1.56)):
            conditioned = prepared.y[:, i].copy()
            start = add_ligand_bolus(cell.species, conditioned, "E", dose) if dose else conditioned
            signal = solve(cell, start, CLOCKS, tolerance)
            arms[key] = (weights["MYC"] @ signal.y).tolist()
        runs[str(h)] = dict(MYC_nmol=arms, EGF24_vs_mock=denominator_sensitivity(arms["EGF"], arms["mock"]))
    return dict(runs=runs, clock_minutes=CLOCKS, grade=grade, insulin_nM=1722., EGF_nM=1.56,
                primary_fold=runs["18"]["EGF24_vs_mock"]["1440"], contributing_MYCs=contributors["MYC"],
                sbml_sha256=sha256(xml.encode()).hexdigest(), script_sha256=sha(Path(__file__)),
                plan_sha256=sha(ROOT/"docs/HILLIS_MYC_FORECAST_PLAN.md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grade", choices=["standard", "tight"], required=True)
    args = parser.parse_args()
    save(RESULTS / ("hillis_native_myc_forecast_" + args.grade + ".json.gz"), simulate(args.grade))
