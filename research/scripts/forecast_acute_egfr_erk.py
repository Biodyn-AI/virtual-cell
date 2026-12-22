"""Simulate an acute EGFR kinase interruption and retain native and background-adjusted readouts."""
import argparse
from math import isfinite
from pathlib import Path

import libsbml
import numpy as np

from audit_egfr_ras_input_flux import annotate
from fit_erk_rna_response import background, solve
from score_flat90_transfer import ROOT, RESULTS, require, save, sha
from simulate_egfr_kinase_block import adjusted_rates,audited_constants
from vhcell.preincubation import add_ligand_bolus
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PLAN=ROOT/'docs/ACUTE_EGFR_ERK_CHALLENGE.md'
CASES={'native':(24,0.,.0004,1e-8),'native_tight':(24,0.,.0004,1e-9),
       'overnight':(16,0.,.0004,1e-8),'retained_insulin':(24,1722.,.0004,1e-8),
       'purified_exchange':(24,0.,.000065,1e-8),'zero_exchange':(24,0.,0.,1e-8)}
CLOCKS=np.arange(3061)


def response_scale(amounts,before_egf):
    increment=amounts[0]-before_egf
    if increment<=0:
        return None
    return [(v-before_egf)/increment for v in amounts]


def half_crossing(clocks,scaled):
    if len(clocks)!=len(scaled) or any(not isfinite(x) for x in [*clocks,*scaled]) or any(
            r<=l for l,r in zip(clocks,clocks[1:])):
        raise ValueError('Incompatible clocks or normalized signal')
    for left,right,start,end in zip(clocks,clocks[1:],scaled,scaled[1:]):
        if start>.5 and end<=.5:
            return float(left+(right-left)*(start-.5)/(start-end))
    return None


def simulate(case,folder):
    hours,insulin,basal_value,rtol=CASES[case]
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    rhs=ConcentrationRHS(xml,{k:{'E':3.12,'INS':1722.}.get(k,0.) for k in LIGANDS})
    weights,_,basal_key=annotate(model,rhs)
    require(abs(model.getParameter(basal_key).getValue()-.0004)<1e-14,'Unexpected basal exchange rate')
    rhs.roadrunner[basal_key]=basal_value
    kinases,_,_=audited_constants(model)
    grown=solve(rhs,rhs.initial_state,[0,1440],rtol).y[:,-1].copy()
    for ligand in LIGANDS:
        grown[rhs.species.index(ligand)]=insulin if ligand=='INS' else 0.
    deprived=solve(rhs,grown,[0,hours*60],rtol).y[:,-1]
    pulse=add_ligand_bolus(rhs.species,deprived,'E',15.6)
    activated=solve(rhs,pulse,[0,10],rtol).y[:,-1]
    markers=('pEGFR','RasT','ppMEK','ppERK')
    before={m:float(weights[m]@deprived) for m in markers}
    start={m:float(weights[m]@activated) for m in markers}
    outcomes={}
    checkpoints=[0,5,10,15,20,30,45,60,90,120,180,210,240,300,420,600,900,1200,1230,1800,2400,3000,3060]
    dense={}
    for residual in (0.,.01,.1,.3,1.):
        for key,value in adjusted_rates(kinases,list(kinases),residual).items():
            rhs.roadrunner[key]=value
        states=solve(rhs,activated.copy(),CLOCKS/60.,rtol).y
        curves={}
        for marker in markers:
            amounts=weights[marker]@states
            require(np.isfinite(amounts).all() and start[marker]>0,'Invalid pooled assay trajectory')
            own=amounts/start[marker]
            corrected=response_scale(amounts,before[marker])
            dense[f'{residual:g}_{marker}']=amounts
            curves[marker]=dict(own_fold=own[checkpoints].tolist(),own_half_seconds=half_crossing(CLOCKS,own),
                                induced_fold=[corrected[t] for t in checkpoints] if corrected is not None else None,
                                induced_half_seconds=half_crossing(CLOCKS,corrected) if corrected is not None else None,
                                maximum_rise_above_intervention=float(max(own)-1))
        outcomes[f'{residual:g}']=curves
    folder.mkdir(exist_ok=True)
    dense_path=folder/(case+'.npz')
    np.savez_compressed(dense_path,seconds=CLOCKS,**dense)
    save(folder/(case+'.json'),dict(case=case,starved_hours=hours,insulin_nM=insulin,basal_ras_exchange_per_s=basal_value,
         baseline=before,intervention_start=start,sampled_seconds=checkpoints,arms=outcomes,rtol=rtol,
         dense_sha256=sha(dense_path),script_sha256=sha(Path(__file__)),plan_sha256=sha(PLAN)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('case',choices=CASES)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    simulate(args.case,args.output)
