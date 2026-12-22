"""Check fully historical-forecast-free ablations and a shrunken assay-matched control reference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from organoid_recipient_calibration import experts,fit_ensemble
from organoid_recipient_calibration_score import summarize,read_outcome_rows
from organoid_fitness_score import patient_means
from organoid_trplet_score import axis_map
import pandas as pd


def fit(folder,panel):
    p=folder/panel
    with np.load(folder/'training.npz') as b:
        x,y,units,tissues,genes=(b[k] for k in ['expression','train_y','units','tissue','genes'])
    with np.load(p/'forecast.npz') as b:
        target=b['genes'];names=b['methods'];values=b['forecasts'];held_units=b['units']
        control=values[list(names).index('raw_control_433'),0]
    y=y[:,axis_map(genes,target)]
    cal=np.arange(len(y));held=np.arange(len(y),len(x))
    order=sorted(cal,key=lambda i:hashlib.sha256(('recipient-calibration-v1:'+units[i]).encode()).hexdigest())
    spec=json.loads((folder/'training.json').read_text())
    nfold=len(cal) if spec.get('fold_policy')=='leave_one_donor_out' else 5
    fold=np.empty(len(y),int);fold[order]=cal%nfold
    oo={}
    for k in range(nfold):
        idx=cal[fold==k]
        pred=experts(x,tissues,y,{},cal[fold!=k],idx)
        for name,v in pred.items():
            if name not in oo:oo[name]=np.empty_like(y)
            oo[name][idx]=v
    prediction=experts(x,tissues,y,{},cal,held)
    only_local=list(oo)
    # These strata use only within-laboratory variation among prior organoid screens.
    variation=np.nanstd(y,axis=0)
    local_bins=np.searchsorted(np.quantile(variation,[.25,.5,.75]),variation)
    oo['control']=np.repeat(control[None],len(y),axis=0)
    prediction['control']=np.repeat(control[None],len(held),axis=0)
    models={'local_only_global':(only_local,False),'local_only_local_strata':(only_local,True),
            'control_plus_local_static':(['calibration_mean','calibration_median','control'],True),
            'control_plus_local_tissue':(['calibration_mean','calibration_median','calibration_tissue','control'],True)}
    extra={n:fit_ensemble(oo,prediction,y,local_bins,m,s)[0] for n,(m,s) in models.items()}
    np.savez_compressed(p/'robustness_forecast.npz',genes=target,methods=list(extra),forecasts=np.array(list(extra.values())),
                        units=held_units,tissue=tissues[held])


def score(index,folder,panel):
    p=folder/panel
    with np.load(p/'robustness_forecast.npz') as b:
        methods=b['methods'].tolist();pred=b['forecasts'];genes=b['genes'];units=b['units'];tissue=b['tissue']
    with np.load(p/'forecast.npz') as orig:
        values=orig['forecasts'];names=list(orig['methods'])
        if not np.array_equal(genes,orig['genes']):raise ValueError('Robustness gene panel differs')
        include=['registered_ensemble','global_ensemble','without_transferred_predictors','calibration_median']
        pred=np.concatenate([pred,values[[names.index(k) for k in include]]])
        methods+=include
    with np.load(folder/'training.npz') as b:
        models=b['held_models'];groups=b['groups'][axis_map(b['ids'],models)]
    release=index/'organoid_94_gene_effect.npz'
    with np.load(release) as raw:
        rg=raw['symbol'];ok=~pd.Index(rg).duplicated(keep=False)
    y=read_outcome_rows(release,models)[:,ok][:,axis_map(rg[ok],genes)]
    y=patient_means(y,groups,units)
    valid=np.isfinite(y).sum(0)>=5
    receipt=summarize(y[:,valid],methods,pred[:,:,valid],tissue,'calibration_median')
    (p/'robustness_scores.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['fit','score']);parser.add_argument('index',type=Path)
    parser.add_argument('output',type=Path);args=parser.parse_args()
    for panel in ['published','all']:
        if args.action=='fit':fit(args.output,panel)
        else:score(args.index,args.output,panel)
