"""Frozen historical MOFA+ fit and strictly inductive cross-assay prediction."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy import linalg


def conditional_factors(x,loadings,second,taus):
    rows=[]
    for item in x:
        use=np.isfinite(item);w=loadings[use];t=taus[use]
        # Uncertainty of each fitted loading also contributes to the posterior precision.
        gram=w.T@(t[:,None]*w)+np.diag(1+(t[:,None]*(second[use]-w*w)).sum(axis=0))
        rows.append(linalg.solve(gram,w.T@(t*item[use]),assume_a='pos'))
    return np.array(rows)


def train(input_archive,output,balanced_only=False):
    from mofapy2.run.entry_point import entry_point
    a=np.load(input_archive)
    lineage=np.unique(np.r_[a['t'],a['at']]);t=np.r_[a['t'],a['at']]
    views=[np.vstack([a['x'],np.full((len(a['ay']),a['x'].shape[1]),np.nan)]),
           (t[:,None]==lineage).astype(float),np.vstack([a['z'],a['az']]),np.vstack([a['y'],a['ay']])]
    mu=[np.nanmean(v,axis=0) for v in views];sd=[np.maximum(np.nanstd(v,axis=0),1e-6) for v in views]
    normalized=[(v-m)/s for v,m,s in zip(views,mu,sd)]
    query=np.hstack(((a['xt']-mu[0])/sd[0],((a['tt'][:,None]==lineage)-mu[1])/sd[1]))
    forecasts={}
    for k in (16,32):
        for balanced in ((True,) if balanced_only else (False,True)):
            with contextlib.redirect_stdout(sys.stderr):
                fit=entry_point();fit.set_data_options(center_groups=False,use_float32=True)
                fit.set_data_matrix([[v.copy()] for v in normalized],likelihoods=['gaussian']*4,views_names=['pilot','tissue','native_bridge','DIA_targets'])
                fit.set_model_options(factors=k,spikeslab_weights=True,ard_weights=True)
                fit.set_train_options(iter=180,freqELBO=10,convergence_mode='medium',seed=36177,weight_views=balanced,quiet=True)
                fit.build();fit.run()
            nodes=fit.model.getNodes();moments=nodes['W'].getExpectations();precision=nodes['Tau'].getExpectation()
            w=np.vstack([m['E'] for m in moments[:2]]).astype(float)
            second=np.vstack([m['E2'] for m in moments[:2]]).astype(float);tau=np.concatenate([u[0] for u in precision[:2]]).astype(float)
            latent=conditional_factors(query,w,second,tau)
            name=f'mofa_{k}_'+('balanced' if balanced else 'native')
            forecasts[name]=(mu[3]+(latent@moments[3]['E'].T)*sd[3]).astype('float32')
            if balanced:
                # MOFA applies inverse view-size weights (mean one) to its factor
                # update. Also evaluate that same weighted posterior in new donors.
                inv=1/np.array([v.shape[1] for v in views]);vw=len(inv)*inv/inv.sum()
                weighted_tau=np.concatenate([u[0]*b for u,b in zip(precision[:2],vw[:2])]).astype(float)
                conditional=conditional_factors(query,w,second,weighted_tau)
                forecasts[name+'_posterior']=(mu[3]+(conditional@moments[3]['E'].T)*sd[3]).astype('float32')
            print('completed',name,file=sys.stderr,flush=True)
    np.savez_compressed(output,**forecasts)


def score(folder):
    from multitask_protein import bootstrap
    from superiority_protein_external import calibrate
    reports={}
    for mode in ('rppa','tmt','external'):
        source=np.load(folder/mode/'inputs.npz');candidate=np.load(folder/mode/'forecasts.npz')['transfer_stack']
        forecasts=dict(np.load(folder/'mofa'/(mode+'.npz')));sensitivity=folder/'mofa'/(mode+'_sensitivity.npz')
        if sensitivity.exists():
            forecasts.update({k:v for k,v in np.load(sensitivity).items() if k.endswith('_posterior')})
        forecasts['transfer_stack']=candidate
        truth=np.load(folder/mode/'held.npz')['y']
        for panel in np.unique(source['panel']):
            use=source['panel']==panel
            if mode=='external':
                calibration=use&source['cal'];use=use&~source['cal'];keep=np.isfinite(truth[calibration]).sum(0)>=4
                sd=np.maximum(.1,np.nanstd(truth[calibration][:,keep],axis=0));yy=truth[use][:,keep]
                predictions={k:calibrate(v[calibration][:,keep].astype(float),truth[calibration][:,keep],v[use][:,keep].astype(float)) for k,v in forecasts.items()}
                group=source['donor'][use]
            else:
                sd=np.nanstd(source['y'],axis=0);yy=truth[use];predictions={k:v[use] for k,v in forecasts.items()};group=source['tb'][use]
            names=list(predictions);loss=np.array([np.nanmean(abs(v-yy)/sd,axis=1) for v in predictions.values()]);mae=loss.mean(1)
            idx=names.index('transfer_stack');alt=[i for i in range(len(names)) if i!=idx];best=min(alt,key=lambda j:mae[j])
            reports[mode+'_'+panel]=dict(errors=dict(zip(names,mae.tolist())),best_mofa=names[best],gain=float(mae[best]-mae[idx]),ci95_reselect=bootstrap(loss,group,idx,alt))
    (folder/'mofa/scores.json').write_text(json.dumps(reports,indent=2)+'\n');print({k:v['gain'] for k,v in reports.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('stream','sensitivity','score'));parser.add_argument('folder',type=Path,nargs='?');args=parser.parse_args()
    if args.stage in ('stream','sensitivity'):train(io.BytesIO(sys.stdin.buffer.read()),sys.stdout.buffer,args.stage=='sensitivity')
    else:score(args.folder)
