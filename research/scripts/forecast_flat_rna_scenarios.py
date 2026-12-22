"""Run both RNA reference definitions across registered ambiguous preparation schedules."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from fit_erk_rna_response import solve
from fit_flat_rna_promoters import development_targets
from forecast_flat_rna_promoters import assay_folds
from native_rna_coverage import write
from predict_egf_glycolysis import scaled
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

MINUTES = [0,30,60,120]


def protocol_scenarios():
    schedules = {(h,d):['GSE33538'] for h in (0,18,24,48) for d in (10,20,50)}
    for hours in (0,6,12,18,24):
        schedules.setdefault((hours,50),[]).append('GSE14987')
    return schedules


def scenario_rows(genes, treated, control):
    if treated.shape != control.shape or treated.shape != (len(genes),len(MINUTES)):
        raise ValueError('RNA matrices and registered minute grid must agree')
    own = assay_folds(treated,None,MINUTES,MINUTES)
    matched = assay_folds(treated,control,MINUTES,MINUTES)
    return {g:{'own_t0':t.tolist(),'matched_pbs':m.tolist()} for g,t,m in zip(genes,own,matched)}


def forecast(source, expected):
    sbml = source.read_text()
    if sha256(sbml.encode()).hexdigest() != expected:
        raise ValueError('The supplied SBML does not match the registered donor')
    rhs = ConcentrationRHS(sbml,dict.fromkeys(LIGANDS,0.))
    genes = sorted(set(development_targets())-{'CDH1'})
    mrna = [rhs.species.index('m_'+g) for g in genes]
    schedules = protocol_scenarios()
    hours_grid = sorted({h for h,_ in schedules})
    standard, report = {}, []
    for rtol in (1e-9,1e-11):
        prep = preincubate(rhs,hours_grid[-1]*3600,rtol=rtol,atol=1e-14,
                           sample_seconds=tuple(3600*h for h in hours_grid[1:-1]))
        if not np.array_equal(prep.t,np.asarray(hours_grid)*3600):
            raise ValueError('Preincubation does not match the scenario clock')
        for i,hours in enumerate(hours_grid):
            # Each dose in a preparation shares the same contemporaneous vehicle arm.
            initial = prep.y[:,i]
            control = solve(rhs,initial,MINUTES,rtol).y
            for dose in sorted(d for h,d in schedules if h == hours):
                treated = solve(rhs,add_ligand_bolus(rhs.species,initial,'E',dose*.156),MINUTES,rtol).y
                matrices = (initial,control,treated)
                if rtol == 1e-9:
                    standard[hours,dose] = matrices
                else:
                    precision = [scaled(np,old,new,1e-9) for old,new in zip(standard[hours,dose],matrices)]
                    if max(precision) > 1:
                        raise ValueError(f'Unconverged preparation {hours} h, {dose} ng/mL: {precision}')
                    report.append(dict(withdrawal_h=hours,dose_ng_ml=dose,dose_nM=dose*.156,
                                       series=schedules[hours,dose],all_state_precision=precision,
                                       genes=scenario_rows(genes,treated[mrna],control[mrna])))
            print(f'{rtol:g} completed {hours} h',flush=True)
    return dict(sbml_sha256=expected,full_state_count=len(rhs.species),minutes=MINUTES,
                precision_order=['preparation','PBS','EGF'],scenarios=report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sbml',type=Path,required=True)
    p.add_argument('--sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    write(args.output,forecast(args.sbml,args.sha256))
