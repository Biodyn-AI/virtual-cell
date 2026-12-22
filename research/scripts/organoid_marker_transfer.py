"""Fit RNA-to-fitness models for named targets in historical conventional cell lines."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge

from organoid_fitness_assay import cell_folds, ridge_rna
from organoid_fitness_deviations import simplex_weights
from organoid_tissue_response import FIGURE_GENES, reference


def marker_experts(x,y,t,q,qt,target_columns):
    mu=x.mean(0,dtype=float)
    sigma=np.maximum(x.std(0,dtype=float),.1)
    a=(x-mu)/sigma
    b=(q-mu)/sigma
    groups=np.unique(t)
    design_t=np.array(t)[:,None]==groups
    query_t=np.array(qt)[:,None]==groups
    average=y.mean(0,dtype=float)
    answers={'mean':np.broadcast_to(average,(len(q),len(average))),
             'tissue_mean':reference(y,t,qt,np.mean),
             'ridge':ridge_rna(x,y,q,[1.])[1.]}
    associations=np.abs(a.T@(y-average))
    for j,c in enumerate(target_columns):
        cis=Ridge(alpha=.4).fit(np.column_stack((a[:,c],design_t)),y[:,j])
        def save(key,column):
            if key not in answers:answers[key]=np.empty((len(q),len(target_columns)))
            answers[key][:,j]=column
        save('cis_tissue',cis.predict(np.column_stack((b[:,c],query_t))))
        order=np.argsort(-associations[:,j],kind='stable')
        for k in (32,128):
            top=order[:k]
            design=np.column_stack((a[:,top],design_t))
            test=np.column_stack((b[:,top],query_t))
            for penalty in (.01,.05):
                model=ElasticNet(alpha=penalty,l1_ratio=.5,max_iter=5000).fit(design,y[:,j])
                save(f'elastic_{k}_{penalty}',model.predict(test))
    return answers


def fit(folder,out,assay_reference):
    with np.load(folder/'priors.npz',allow_pickle=False) as d:
        x,t,patients,q,qt,ids,all_genes=(d[n] for n in ('lx','lt','line_patients','qx','qt','ids','genes'))
        columns=np.flatnonzero(np.isin(all_genes,FIGURE_GENES))
        genes=all_genes[columns]
        y=d['ly'][:,columns]
    folds=cell_folds(patients)
    oof={}
    for f in np.unique(folds):
        take=folds==f
        for key,p in marker_experts(x[~take],y[~take],t[~take],x[take],t[take],columns).items():
            if key not in oof:oof[key]=np.empty(y.shape)
            oof[key][take]=p
    bank=marker_experts(x,y,t,np.vstack((q,x)),np.r_[qt,t],columns)
    methods=list(bank)
    stack=np.stack(list(bank.values()),axis=-1)
    train=np.stack([oof[k] for k in methods],axis=-1)
    weights=[]; best=[]
    for j in range(len(genes)):
        dev=train[:,j,:]
        target=y[:,j]
        # Center around the response mean to improve conditioning; all weights sum to one.
        z=dev-target.mean()
        w=simplex_weights(z.T@z,z.T@(target-target.mean()))
        i=int(np.argmin(np.mean((dev-target[:,None])**2,axis=0)))
        final=.5*w
        final[i]+=.5
        weights.append(final)
        best.append(i)
    bank['selected_marker']=np.stack([stack[:,j,i] for j,i in enumerate(best)],axis=1)
    bank['marker_ensemble']=np.einsum('igk,gk->ig',stack,weights)
    ref=pd.read_csv(assay_reference,usecols=['Dependency','AdherentMean'])
    ref.index=[re.sub(r' \([0-9]+\)$','',v) for v in ref.Dependency]
    ref=ref.loc[~ref.index.duplicated(keep=False),'AdherentMean'].loc[genes].to_numpy()
    forecasts={}
    for key,v in bank.items():
        forecasts[key]=v[:len(q)]
        forecasts['calibrated_'+key]=v[:len(q)]-v[len(q):].mean(0)+ref
    out.mkdir(exist_ok=True,parents=True)
    file=out/'marker_forecast.npz'
    np.savez_compressed(file,methods=np.array(list(forecasts)),genes=genes,ids=ids,forecasts=np.stack(list(forecasts.values())))
    record={'forecast_sha':hashlib.sha256(file.read_bytes()).hexdigest(),'input_sha':hashlib.sha256((folder/'priors.npz').read_bytes()).hexdigest(),
            'development_methods':methods,'genes':genes.tolist(),'selected':[methods[i] for i in best],'weights':np.asarray(weights).tolist()}
    (out/'marker_seal.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['folder','output','assay_reference']:parser.add_argument(name,type=Path)
    args=parser.parse_args()
    fit(args.folder,args.output,args.assay_reference)
