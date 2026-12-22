"""Generate matched multi-timepoint wild-type RB profiles for a fixed CDK4/6 dose."""
import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np

from lineage_clock import save
from rb_conditioned import PARENT
from rb_growth_gate_native import ASSAY_DOSES, retention
from rb_phase import RB, exchange


CLOCKS=(24,48,72)


def simulate(path):
    import libsbml
    from fit_erk_rna_response import solve
    from forecast_ccne2_medium_release import cdk_rate
    from vhcell.preincubation import add_ligand_bolus
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    xml=gzip.decompress(path.read_bytes())
    if hashlib.sha256(xml).hexdigest()!=PARENT:
        raise ValueError("Unexpected native human cell model")
    cell=ConcentrationRHS(xml.decode(),{name:0. for name in LIGANDS})
    document=libsbml.readSBMLFromString(xml.decode())
    k320=cdk_rate(document.getModel())
    def feed(state):
        medium=add_ligand_bolus(cell.species,exchange(cell,state),"E",3.12)
        return add_ligand_bolus(cell.species,medium,"INS",10000/5.808)

    prepared=solve(cell,feed(cell.initial_state),[0,48*60],1e-8).y[:,-1]
    start=feed(prepared)
    # Include all seven assay points and dose shifts that the earlier calibration used.
    dose=sorted(set(ASSAY_DOSES).union(float(f"{x:.12g}") for x in np.logspace(-6,4,81)))
    indices=[cell.species.index(name) for name in RB]
    panel={str(h):{} for h in CLOCKS}
    for concentration in dose:
        cell.roadrunner["k320_1"]=k320*retention(concentration)
        trajectory=solve(cell,start,np.array([0,*CLOCKS])*60,1e-8)
        if not trajectory.success:
            raise ValueError("Native trajectory failed")
        for i,hour in enumerate(CLOCKS,1):
            panel[str(hour)][str(concentration)]=dict(zip(RB,map(float,trajectory.y[indices,i])))
    return dict(parent_sha256=PARENT,states=len(start),hours=list(CLOCKS),panel=panel)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model",type=Path)
    cli.add_argument("output",type=Path)
    a=cli.parse_args()
    save(a.output,simulate(a.model))
