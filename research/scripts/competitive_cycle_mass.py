"""Freeze and score independent diploid and tetraploid RPE1 G1 clocks from measured birth mass."""
import argparse
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.io import loadmat
from scipy.stats import rankdata, spearmanr

from competitive_cycle import checked
from competitive_cycle_score import empirical,forecasts,score_endpoint
from hms48_source import digest
from lineage_clock import load,save


FILE='41586_2022_4578_MOESM12_ESM.xlsx'
SHA='a01a0f0b67156f5a41db2dcb70ca4314b131d86bb18de3da9ef7e690daa0c03d'
TRAIN_SHA='d4c9062b921a2e3251d853549690c65d69720565a5f8d20bcdf77f5dd8b26468'


def sheet(raw):
    if digest(raw/FILE)!=SHA:
        raise ValueError('Unexpected Nature source workbook')
    ws=load_workbook(raw/FILE,read_only=True,data_only=True)['Figure 3j']
    if [ws.cell(2,k).value for k in range(1,5)]!=['Mass at birth (pg)','Time in G1 (hrs)']*2:
        raise ValueError('Expected paired mass and G1 columns')
    return ws


def estimate(training,ranks,mass=None):
    curves=forecasts(training,ranks)['g1']
    if mass is not None:
        dr,dg,dm=[np.asarray(training[k]) for k in ('rank','g1','relative_mass')]
        # Convert physical mass to a percentile of donor live birth masses for the rank-only estimators.
        donor_percentile=np.interp(mass,np.sort(dm),np.sort(dr))
        curves.update(empirical(donor_percentile,mass,dr,dm,np.minimum(dg,30.)))
        for name,model in training['clocks'].items():
            signal=np.interp(mass,model['size_grid'],model['g1_hours'])
            change=signal-model['ref']
            curves[name+'_dilution']=np.median(dg)+change
            curves[name+'_donor_gain']=model['intercept']+model['gain']*change
            if name=='heldt':
                curves['heldt_raw_dilution']=signal
    curves['six_hours']=np.repeat(6.,len(ranks))
    return {m:np.clip(v,0,30.).tolist() for m,v in curves.items()}


def freeze(raw,old):
    ws=sheet(raw)
    liu=loadmat(checked(raw,'liu-fig3.mat'),simplify_cells=True)['Output_RPE']
    if liu[0,0]!='birth mass (pg)':
        raise ValueError('Receiving mass units require a donor with the same units')
    donor=np.array(liu[1:,[0,4,8]],float)
    mask=np.isfinite(donor).all(axis=1)&(donor>0).all(axis=1)&(donor[:,2]>donor[:,1])
    reference=float(np.median(donor[mask,0]))
    out={}
    for group,col in [('D',1),('T',3)]:
        if ws.cell(1,col).value!=group:
            raise ValueError('Unexpected sample group')
        mass_rows=[(j,ws.cell(j,col).value) for j in range(3,ws.max_row+1)]
        selected=[(j,x) for j,x in mass_rows if isinstance(x,(int,float)) and np.isfinite(x) and x>0]
        ids,mass=zip(*selected)
        mass=np.asarray(mass)
        ranks=(rankdata(mass)-.5)/len(mass)
        budgets={b:estimate(old['lines']['RPE'],ranks,m) for b,m in [('rank_only',None),('absolute_pg',mass/reference)]}
        for values in budgets.values():
            values['chao_median']=np.repeat(old['reference']['held_complete_cycles']['Chao_RPE']['median_g1'],len(mass)).tolist()
        out[group]={'rows':ids,'mass':mass.tolist(),'ranks':ranks.tolist(),'forecasts':budgets}
    return {'file_sha256':SHA,'donor_median_pg':reference,'model_sha256':TRAIN_SHA,'groups':out}


def score(raw,locked):
    ws=sheet(raw);groups={}
    for group,col in [('D',2),('T',4)]:
        panel=locked['groups'][group]
        obs=np.array([ws.cell(j,col).value for j in panel['rows']],float)
        if not (np.isfinite(obs).all() and (obs>0).all()):
            raise ValueError('Incomplete G1 measurements among enrolled birth masses')
        target=np.minimum(obs,30.)
        budgets={}
        for b,m in panel['forecasts'].items():
            totals=score_endpoint(target,{k:np.asarray(v) for k,v in m.items()})
            # Outcome comparisons remain paired by cell. The source has no per-replicate identifiers.
            totals['size_rank_spearman']=float(spearmanr(panel['mass'],obs).statistic)
            budgets[b]=totals
        groups[group]={'restricted_at_30':int((obs>30.).sum()),'observed_hours':obs.tolist(),'by_budget':budgets}
    return {'groups':groups}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('freeze','score'))
    for k in ('raw','frozen','output'):
        cli.add_argument(k,type=Path)
    a=cli.parse_args()
    required=TRAIN_SHA if a.stage=='freeze' else 'd7a0db637796cb2a92bbc283d20c395c02f4f5528e63fee91d05af56750af2ea'
    if digest(a.frozen)!=required:
        cli.error('Supply registered input')
    outcome=(freeze if a.stage=='freeze' else score)(a.raw,load(a.frozen))
    outcome['upstream_sha256']=required
    save(a.output,outcome)
