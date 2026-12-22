"""Predict treated/vehicle RNA folds for the released 0.5 µM palbociclib protocol from SBML."""
import argparse
import gzip
import json
from pathlib import Path

import libsbml
import numpy as np

from fit_erk_rna_response import solve
from forecast_ccne2_medium_release import cdk_rate
from rb_rna_network import receptor_context


def protocol_clocks(hours):
    if not len(hours) or not np.isfinite(hours).all() or min(hours)<0:
        raise ValueError('Provide a finite, nonnegative exposure time in hours')
    clocks=sorted(set(float(h) for h in hours))
    first=sorted({0.,min(24.,max(clocks)),*(h for h in clocks if h<=24.)})
    late=sorted({0.,*(h-24. for h in clocks if h>24.)}) if max(clocks)>24. else []
    return clocks,[60*h for h in first],[60*h for h in late]


def simulate(xml, hours, tolerance=1e-8):
    clocks,day_one,later=protocol_clocks(hours)
    document=libsbml.readSBMLFromString(xml)
    model=document.getModel()
    if model is None:
        raise ValueError('Invalid SBML')
    original=cdk_rate(model)
    prefix='palbo_first_rate_'
    genes=sorted(p.getId()[len(prefix):] for p in model.getListOfParameters() if p.getId().startswith(prefix))
    if len(genes)!=90 or any(model.getParameter('palbo_late_rate_'+g) is None for g in genes):
        raise ValueError('Expected both rate parameters for all 90 RNAs in a released profile')
    rhs=receptor_context(xml)
    rr=rhs.roadrunner
    indices=[rhs.species.index('m_'+g) for g in genes]
    rr['palbo_first_input']=0.;rr['palbo_late_input']=0.
    initial=solve(rhs,rhs.initial_state,[0.,1440.],tolerance).y[:,-1]

    def trajectory(treated):
        rr['k320_1']=original*(.55 if treated else 1.)
        rr['palbo_first_input']=float(treated)
        rr['palbo_late_input']=0.
        early=solve(rhs,initial,day_one,tolerance).y if len(day_one)>1 else initial[:,None]
        stocks={h:early[indices,day_one.index(60.*h)] for h in clocks if h<=24.}
        if later:
            rr['palbo_late_input']=float(treated)
            late=solve(rhs,early[:,-1],later,tolerance).y
            stocks.update({h:late[indices,later.index(60.*(h-24.))] for h in clocks if h>24.})
        return np.asarray([stocks[h] for h in clocks])
    vehicle=trajectory(False)
    treated=trajectory(True)
    if np.any(vehicle<=0) or np.any(treated<=0):
        raise ValueError('Nonpositive simulated RNA concentration')
    folds=np.log2(treated/vehicle)
    return dict(dose_uM=.5, hours=clocks, gene_order=genes, log2_treated_over_vehicle=folds.tolist())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sbml',type=Path)
    cli.add_argument('hours',type=float,nargs='+')
    cli.add_argument('--out',type=Path)
    args=cli.parse_args()
    opener=gzip.open if args.sbml.suffix=='.gz' else open
    with opener(args.sbml,'rt') as source:
        forecast=simulate(source.read(),args.hours)
    formatted=json.dumps(forecast,indent=2,allow_nan=False)+'\n'
    if args.out is None:
        print(formatted,end='')
    else:
        args.out.write_text(formatted)
