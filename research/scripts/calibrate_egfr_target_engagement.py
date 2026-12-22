"""Freeze a receptor activity grid and choose its value using the receptor assay alone."""
import argparse
from math import isfinite
from pathlib import Path
from statistics import mean

import libsbml
import numpy as np

from fit_erk_rna_response import background,solve
from score_flat90_transfer import ROOT,RESULTS,read_json,require,save,sha
from simulate_egfr_kinase_block import FREEZE,ROSTER,TIMES,adjusted_rates,audited_constants,protein_weights
from vhcell.rna_regulation_profiles import build_research_profile
from vhcell.signaling_sparse import ConcentrationRHS

GRID=(0.,.001,.003,.01,.03,.1,.3,.5,1.)
PLAN=ROOT/'docs/EGFR_TARGET_ENGAGEMENT_PROTOCOL.md'
FORECAST=RESULTS/'egfr_receptor_activity_grid.json.gz'
CLOCKS=(0,30,60,90,120,150)


def receptor_fit(predicted, observed, omit=None):
    if not observed or observed[0] is None or observed[0]<=0 or not isfinite(observed[0]):
        raise ValueError('Expected a positive measured receptor baseline')
    slots=[i for i in range(1,len(observed)) if observed[i] is not None and observed[i]>0 and isfinite(observed[i])]
    if len(slots)<3:
        raise ValueError('Fewer than three usable post-intervention receptor measurements')
    slots=[i for i in slots if i!=omit]
    err={k:mean(abs(v[i]-observed[i]/observed[0]) for i in slots) for k,v in predicted.items()}
    picked=min(err,key=lambda k:(err[k],float(k)))
    return dict(selected=picked,near_optimal=sorted([k for k,v in err.items() if v<=err[picked]+.02+1e-12],key=float),
                mae=err,slots=slots)


def grid():
    first=read_json(FREEZE)['runs']['forecast-24-current-1e-08.json.gz']
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    doc=libsbml.readSBMLFromString(xml)
    model=doc.getModel()
    rhs=ConcentrationRHS(xml,first['medium_nM'])
    baseline=solve(rhs,rhs.initial_state,[0,1440],1e-8).y[:,-1]
    native,_,trace=audited_constants(model)
    require(trace==first['kinase_rates'],'Native target kinase constants disagree')
    weights,_=protein_weights(model,rhs.species)
    weights['combined_pEGFR_dimers']=weights['surface_pEGFR_dimers']+weights['internal_pEGFR_dimers']
    genes=[*read_json(ROSTER)['target_ids'],'MYC']
    rows=[rhs.species.index('m_'+g) for g in genes]
    simulations={}
    for residual in GRID:
        for key,value in adjusted_rates(native,list(native),residual).items():
            rhs.roadrunner[key]=value
        states=solve(rhs,baseline.copy(),TIMES,1e-8).y
        rna=np.log2(states[rows]/baseline[rows,None])
        pool={g:(w@states/(w@baseline)).tolist() for g,w in weights.items()}
        ref={0.:'complete',.1:'partial',.5:'half',1.:'untreated'}.get(residual)
        if ref:
            for g,v in first['arms'][ref]['protein_folds'].items():
                np.testing.assert_allclose(pool[g],v,rtol=1e-6,atol=1e-9)
        simulations[f'{residual:g}']=dict(protein_folds=pool,rna_log2=dict(zip(genes,rna.tolist())))
    return dict(minutes=TIMES,models=simulations,baseline_protein_nM_litre={g:float(w@baseline) for g,w in weights.items()},
                input_sha256=sha(FREEZE),scorer_sha256=sha(Path(__file__)),plan_sha256=sha(PLAN))


def calibration(source):
    registered=read_json(FORECAST)
    require(registered['plan_sha256']==sha(PLAN) and registered['scorer_sha256']==sha(Path(__file__)),
            'Receptor grid or score definition changed')
    assay=read_json(source)
    times=assay['minutes']
    require(times[0]==0 and sorted(set(times))==times and set(times)<=set(CLOCKS),'Incompatible measured clocks')
    slots=[TIMES.index(t) for t in times]
    estimates={}
    for region in ('combined_pEGFR_dimers','surface_pEGFR_dimers'):
        curves={key:[r['protein_folds'][region][i] for i in slots] for key,r in registered['models'].items()}
        estimates[region]={}
        for label,values in assay['pEGFR_Y1068'].items():
            require(len(values)==len(times),'Receptor observations and clocks disagree')
            estimates[region][label]=dict(complete=receptor_fit(curves,values),omitted={str(times[i]):receptor_fit(curves,values,i)
                                        for i in range(1,len(times)) if values[i] is not None and values[i]>0})
    picked=estimates['combined_pEGFR_dimers']['primary']['complete']['selected']
    downstream={}
    for name,readout in [('MYC','MYC'),('ppERK','ppERK')]:
        if name not in assay:
            continue
        measured=assay[name]['primary']
        usable=[i for i in range(1,len(times)) if measured[i] is not None and isfinite(measured[i])]
        if measured[0] is None or measured[0]<=0 or not usable:
            continue
        errors={}
        for label,key in [('receptor_fit',picked),('initial_hypothesis','0.1'),('constant',None)]:
            tested=registered['models'][key]['protein_folds'][readout] if key is not None else [1.]*len(TIMES)
            errors[label]=mean(abs(tested[slots[i]]-measured[i]/measured[0]) for i in usable)
        downstream[name]=dict(mae_fold=errors,minutes=[times[i] for i in usable])
    primary=read_json(RESULTS/'egfr_kinase_block_gse23135_score.json.gz')['assay_scores']['primary']['observed_log2']
    seq=read_json(RESULTS/'egfr_inhibition_24h_rnaseq_score.json.gz')['observed_log2']
    spec=read_json(ROSTER)
    summaries={}
    for key in sorted({picked,'0.1','0','1'},key=float):
        pred=registered['models'][key]['rna_log2']
        untreated=registered['models']['1']['rna_log2']
        summaries[key]={}
        for panel,roster in [('all',spec['target_ids']),('persistent',spec['repeat_misses'])]:
            good=[g for g in roster if all(v is not None for v in primary[g])]
            tset=[TIMES.index(t) for t in range(180,2701,180)]
            array=mean(mean(abs(pred[g][t]-y) for t,y in zip(tset,primary[g][1:])) for g in good)
            eligible=sorted(set(seq)&set(roster))
            t=TIMES.index(1440)
            seq_error=mean(abs((pred[g][t]-untreated[g][t])-seq[g]) for g in eligible)
            summaries[key][panel]=dict(array_n=len(good),array_mae_log2=array,rnaseq_n=len(eligible),rnaseq_mae_log2=seq_error)
    return dict(grid_sha256=sha(FORECAST),assay_sha256=sha(source),selected_residual=picked,
                receptor_sensitivities=estimates,protein_transfer=downstream,rna_transfer=summaries)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('freeze')
    cal=sub.add_parser('score')
    cal.add_argument('assay',type=Path)
    args=parser.parse_args()
    if args.action=='freeze':
        save(FORECAST,grid())
    else:
        save(RESULTS/'egfr_receptor_only_calibration.json.gz',calibration(args.assay))
