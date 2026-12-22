"""Compute native RB trajectories for Cornwell's timed p21-null MCF10A experiments."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from lineage_clock import save
from rb_phase import RB, exchange, pools

ARMS = ("DMSO", "withdrawal", "MEKi", "CDK46i")


def knockout_state(species, start):
    """Eliminate p21 at initialization, retaining initially bound cyclin/CDK partners."""
    state = np.array(start, copy=True)
    state[species.index("p21")] = 0.0
    for partner in ("Md", "Me", "Ma", "Mb"):
        bound, free = species.index(partner + "p21"), species.index(partner)
        state[free] += state[bound]
        state[bound] = 0.0
    return state


def simulate(ko=True, tol=1.0e-8, hours=30):
    import libsbml
    from fit_erk_rna_response import background, solve
    from forecast_benary_single_cell import kinase_targets
    from forecast_ccne2_medium_release import cdk_rate
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.rna_regulation_profiles import build_research_profile
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    folder = Path(__file__).resolve().parents[1] / "results"
    xml = build_research_profile(background(), "flat90-pol2", folder)[0]
    doc = libsbml.readSBMLFromString(xml)
    model = doc.getModel()
    cell = ConcentrationRHS(xml, {k: 0.0 for k in LIGANDS})
    rates = dict(kinase_targets(model)["MEK"].values())
    rates["k320_1"] = cdk_rate(model)
    state = cell.initial_state.copy()
    if ko:
        reaction = model.getReaction("vTL26")
        if (
            reaction.getProduct(0).getSpecies() != "p21"
            or libsbml.formulaToL3String(reaction.getKineticLaw().getMath())
            != "k28_1 * m_CDKN1A * Cytoplasm"
        ):
            raise ValueError("Unexpected p21 translation law")
        cell.roadrunner["k28_1"] = 0.0
        state = knockout_state(cell.species, state)

    def feed(state):
        medium = add_ligand_bolus(cell.species, exchange(cell, state), "E", 3.12)
        return add_ligand_bolus(cell.species, medium, "INS", 10000 / 5.808)

    tau = np.arange(0.0, hours + 0.5, 0.5)
    prepared = solve(cell, feed(state), [0.0, 48 * 60], tol).y[:, -1]
    knockout_ids = [
        cell.species.index(name) for name in ("p21", "Mdp21", "Mep21", "Map21", "Mbp21")
    ]
    curves = {}
    for arm in ARMS:
        for name, value in rates.items():
            fraction = (
                11 / 3011
                if arm == "CDK46i" and name == "k320_1"
                else 0.01 if arm == "MEKi" and name != "k320_1" else 1.0
            )
            cell.roadrunner[name] = value * fraction
        start = exchange(cell, prepared) if arm == "withdrawal" else feed(prepared)
        history = solve(cell, start, tau * 60, tol).y
        if ko and np.max(np.abs(history[knockout_ids])) > 1.0e-10:
            raise ValueError("p21 appeared in its protein-null simulation")
        rb = {name: history[cell.species.index(name)] for name in RB}
        curves[arm] = {name: list(a) for name, a in rb.items()}
        curves[arm]["pRB_fraction"] = pools(rb)["S807_811_fraction"].tolist()
    return {
        "arms": curves,
        "hours": tau.tolist(),
        "p21_knockout": ko,
        "preparation_hours": 48,
        "serum_modeled": False,
        "MEK_retention": 0.01,
        "CDK46_retention": 11 / 3011,
        "rb_species": RB,
        "states": len(state),
        "tolerance": tol,
        "parent_model_sha256": hashlib.sha256(xml.encode()).hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wildtype", action="store_true")
    parser.add_argument("--tolerance", type=float, default=1.0e-8)
    parser.add_argument("--hours", type=int, choices=(30, 48), default=30)
    args = parser.parse_args()
    save(args.output, simulate(not args.wildtype, args.tolerance, args.hours))
