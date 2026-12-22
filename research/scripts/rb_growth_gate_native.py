"""Native wild-type RB response at 24 h under the Harvard palbociclib doses."""
import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np

from lineage_clock import save
from rb_conditioned import PARENT
from rb_phase import RB, exchange, pools


def retention(dose_um):
    return 11 / (11 + 1000 * dose_um)


ASSAY_DOSES = (0., .01, .031623, .1, .31623, 1., 3.1623, 10.)


def simulate(path, dense=False):
    import libsbml
    from fit_erk_rna_response import solve
    from forecast_ccne2_medium_release import cdk_rate
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    xml = gzip.decompress(path.read_bytes())
    if hashlib.sha256(xml).hexdigest() != PARENT:
        raise ValueError("Unexpected 1,198-state signaling profile")
    cell = ConcentrationRHS(xml.decode(), {name: 0. for name in LIGANDS})
    document = libsbml.readSBMLFromString(xml.decode())
    k320 = cdk_rate(document.getModel())

    def feed(state):
        medium = add_ligand_bolus(cell.species, exchange(cell, state), "E", 3.12)
        return add_ligand_bolus(cell.species, medium, "INS", 10000 / 5.808)

    prepared = solve(cell, feed(cell.initial_state), [0, 48 * 60], 1e-8).y[:, -1]
    start = feed(prepared)
    readings = {}
    doses = ASSAY_DOSES
    if dense:
        doses = sorted(set(ASSAY_DOSES).union(float(f"{x:.12g}") for x in np.logspace(-5, 3, 33)))
    for dose in doses:
        cell.roadrunner["k320_1"] = k320 * retention(dose)
        final = solve(cell, start, [0, 24 * 60], 1e-8).y[:, -1]
        rb = {name: float(final[cell.species.index(name)]) for name in RB}
        # The epitope stains phosphorylated RB abundance. A total-RB division
        # would predict a different assay, so retain both pools for inspection.
        converted = pools(rb)
        readings[str(float(dose))] = dict(retention=retention(dose), species=rb,
                                          abundance=float(converted["S807_811"]))
    return dict(parent_sha256=PARENT, readings=readings, states=len(start))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sbml", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--dense", action="store_true", help="Simulate the registered exposure-calibration grid")
    args = cli.parse_args()
    save(args.output, simulate(args.sbml, args.dense))
