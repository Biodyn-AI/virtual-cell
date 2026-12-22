"""Transfer the frozen repolarization ranking to the independently dosed Pan laboratory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from human_coupling_v3 import channel_blocks, digest, run_one, simulate
from human_coupling_v3_fda import draw, run_job
from human_coupling_v3_score import MODEL, estimate, features, matrix


def run(source,native,library,out,workers):
    if out.exists():raise ValueError('Frozen Pan simulations already exist')
    hill={row['drug']:row for row in csv.DictReader((source/'newCiPA.csv').open())};design=json.loads((source/'pan_design_um.json').read_text())
    default={k:float(v) for k,v in (line.split() for line in (source/'fda_pars.txt').read_text().splitlines())};initial=np.loadtxt(source/'fda_states.txt',usecols=[1]);
    with zipfile.ZipFile(source/'fda_herg_results.zip') as archive:kinetic_drugs={n.split('_boot_pars')[0] for n in archive.namelist() if n.endswith('_boot_pars.csv')}
    native_jobs=[];fda_jobs=[]
    for drug,concs in sorted(design.items()):
        if len(concs)<2 or np.any(np.diff(concs)<=0):raise ValueError(drug)
        kinetics=draw(source/'fda_herg_results.zip',drug)[0] if drug in kinetic_drugs else None
        for dose,um in enumerate(concs,1):
            b=channel_blocks(hill[drug],um)
            for mode in ('full','herg_only','no_calcium'):native_jobs.append((native,drug,dose,um,b,mode))
            fda_jobs.append((library,default,initial,drug,dose,um,b,None,'matched_static',3))
            if kinetics is not None:fda_jobs.append((library,default,initial,drug,dose,um,b,kinetics,'dynamic',30))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        nr=list(pool.map(run_one,native_jobs));fr=list(pool.map(run_job,fda_jobs))
    result=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),dose_sha256=digest(source/'pan_design_um.json'),
                native=dict(vehicle=simulate(native,np.zeros(7),'full'),rows=nr),
                fda=dict(vehicle=run_job((library,default,initial,'vehicle',0,0.,np.zeros(7),None,'vehicle',30)),rows=fr))
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def fda_features(frame,raw,mode,beat):
    base=raw['vehicle']['apd'][beat];rows=[(z['drug'],z['dose'],z['apd'][beat]) for z in raw['rows'] if z['mode']==mode]
    x=pd.DataFrame(rows,columns=['drug','dose','value']).set_index(['drug','dose']).value.fillna(base).reindex(frame.index)
    f=frame.copy();f['native_full']=x-base
    return f,base


def freeze(a,pan_path,out):
    if out.exists():raise ValueError('Pan calibrated forecasts already frozen')
    old=json.loads((a/'comparison_forecasts.json').read_text());old_native=json.loads((a/'native.json').read_text());old_fda=json.loads((a/'fda.json').read_text());test=json.loads(pan_path.read_text())
    fit,base=features(old_native);query,_=features(test['native']);obs=pd.DataFrame(old['development_outcomes']).set_index(['drug','dose']).value;models={}
    models['vehicle']=np.zeros(len(query));scales={}
    for mode in ('native_full','native_no_calcium','native_herg_only'):models[mode]=query[mode].to_numpy()
    for method,config in old['fit'].items():
        if method in models:continue
        train,trainer_scale,target_raw=fit,base,query
        fit_name=method
        if method.startswith('fda_'):
            mode='matched_static' if 'matched_static' in method else 'dynamic';beat='30' if '30' in method else '3'
            train,trainer_scale=fda_features(fit,old_fda,mode,beat);target_raw,_=fda_features(query,test['fda'],mode,beat)
            if method.endswith('plus_channels'):fit_name=MODEL
            elif method.endswith('scaled'):fit_name='native_calibrated'
            else:models[method]=target_raw.native_full.to_numpy();scales[method]=trainer_scale;continue
        x=matrix(train.loc[obs.index],fit_name,trainer_scale);z=matrix(target_raw,fit_name,trainer_scale)
        models[method]=estimate(x,obs.to_numpy(),z,config['penalty'],config['gamma']);scales[method]=trainer_scale
    frame=pd.DataFrame(models,index=query.index)
    for k in frame:frame[k]*=100/scales.get(k,base)
    concentrations={(z['drug'],z['dose']):z['micromolar'] for z in test['native']['rows'] if z['mode']=='full'};frame['micromolar']=[concentrations[idx] for idx in frame.index]
    # The FDA archive lacks kinetic fits for flecainide, which is outside the 15-drug primary panel.
    rows=json.loads(frame.reset_index().to_json(orient='records',double_precision=15))
    frozen=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),parent_sha256=digest(a/'comparison_forecasts.json'),native_sha256=digest(pan_path),primary_winner='native_full',excluded_preview='clarithromycin',forecasts_pct=rows)
    out.write_text(json.dumps(frozen,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='stage',required=True)
    v=sub.add_parser('simulate')
    for key in ('source','native','library','out'):v.add_argument(key,type=Path)
    v.add_argument('--workers',type=int,default=3);v=sub.add_parser('freeze')
    for key in ('a','pan','out'):v.add_argument(key,type=Path)
    args=p.parse_args()
    if args.stage=='simulate':run(args.source,args.native,args.library,args.out,args.workers)
    else:freeze(args.a,args.pan,args.out)
