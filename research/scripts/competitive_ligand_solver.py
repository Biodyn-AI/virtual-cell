"""Check whether the specialist's registered outputs change when tightening both CVODE tolerances."""
import argparse
from pathlib import Path

import numpy as np

from competitive_ligand import LINES,MARKERS,TARGETS
from competitive_ligand_score import specialist
from lineage_clock import load,save


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('raw','scores','output'):p.add_argument(arg,type=Path)
    a=p.parse_args()
    tight=specialist(a.raw/'PEtab_Kemmer2022.zip',1e-9,1e-11)
    anchor=load(a.scores)['Kemmer']
    diffs={}
    for line in LINES:
        for marker in MARKERS:
            for i,ligand in enumerate(TARGETS):
                original=np.asarray(anchor[line][marker]['specialist_values'][i])
                absolute=abs(tight[line,ligand,marker]-original)
                diffs['_'.join((line,ligand,marker))]={'max_absolute':float(absolute.max()),
                                                       'max_relative':float(np.max(absolute/abs(original)))}
    if max(r['max_relative'] for r in diffs.values())>1.e-4:
        raise ValueError('Numerical convergence of the fitted specialist needs investigation')
    save(a.output,diffs)
