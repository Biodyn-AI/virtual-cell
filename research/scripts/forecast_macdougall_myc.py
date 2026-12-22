"""Forecast the modeled EGF and insulin contribution to the Toronto refeeding experiment."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from fit_erk_rna_response import background, solve
from score_flat90_transfer import ROOT, RESULTS, save, sha
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS


def forecast(grade):
    xml, _ = build_research_profile(background(), "flat90-pol2", RESULTS)
    medium = {name: {"E": 3.12, "INS": 1722.0}.get(name, 0.0) for name in LIGANDS}
    cell = ConcentrationRHS(xml, medium)
    times = [0, *[60 * hour for hour in range(1, 25)]]
    rtol = {"standard": 1e-8, "tight": 1e-9}[grade]
    grew = solve(cell, cell.initial_state, [0, 1440, 2880], rtol).y
    observables = {g: cell.species.index("m_"+g) for g in ("MYC", "CCND2", "CDKN1A", "CCNB1")
                   if "m_"+g in cell.species}
    observables["MYC_protein"] = cell.species.index("cMyc")
    positions = [cell.species.index(name) for name in medium]
    fresh = np.array(list(medium.values()))
    starvation = fresh.copy()
    starvation[list(medium).index("E")] = 0.
    runs = {}
    for column, hours in enumerate((24, 48), 1):
        # A medium replacement changes free extracellular doses, leaving receptor-bound molecules intact.
        start = grew[:, column].copy()
        start[positions] = starvation
        conditioned = solve(cell, start, [0, 1440], rtol).y[:, -1].copy()
        conditioned[positions] = fresh
        fed = solve(cell, conditioned, times, rtol).y
        runs[str(hours)] = {g: (fed[i] / conditioned[i]).tolist() for g, i in observables.items()}
    return dict(preconditioning_hours=[24, 48], minutes=times, present_observables=list(observables),
                grade=grade, folds_vs_own_starved_sample=runs, sbml_sha256=sha256(xml.encode()).hexdigest(),
                script_sha256=sha(Path(__file__)), plan_sha256=sha(ROOT/"docs/MACDOUGALL_DISTAL_MYC_PLAN.md"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--grade", required=True, choices=["standard", "tight"])
    args = cli.parse_args()
    save(RESULTS / ("macdougall_refeeding_forecast_"+args.grade+".json.gz"), forecast(args.grade))
