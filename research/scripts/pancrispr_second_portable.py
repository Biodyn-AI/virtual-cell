"""Compile numeric L200 parameters and replay them without any recipient nonlandmark outcomes."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pancrispr_second import STUDY, PRIMARY
from pancrispr_landmark import standardize, severity
from organoid_trplet import digest
from organoid_trplet_score import axis_map


def fit_sparse(x,y,indices,penalty):
    p=indices.shape[1];weights=np.zeros(indices.shape,dtype='f4');length=(indices>=0).sum(1)
    for width in np.unique(length):
        use=np.flatnonzero(length==width);cov=x.T@x;co=x.T@y[:,use]
        for start in range(0,len(use),256):
            jj=np.arange(start,min(start+256,len(use)));group=use[jj];idx=indices[group,:width]
            gram=cov[idx[:,:,None],idx[:,None,:]].copy();gram[:,np.arange(width),np.arange(width)]+=penalty
            weights[group,:width]=np.linalg.solve(gram,co[idx,jj[:,None]][:,:,None])[:,:,0]
    return np.maximum(indices,0).astype('i2'),weights


def build(root):
    primary=root/'analyses'/PRIMARY;second=root/'analyses'/STUDY;dest=primary/'portable'; dest.mkdir(exist_ok=True)
    base=primary/'project_all.npz';source_receipt=json.loads((primary/'project_all_seal.json').read_text());h=primary/'history.npz'
    if digest(base)!=source_receipt['forecast_sha256'] or digest(h)!=json.loads((primary/'roster_seal.json').read_text())['history_sha256']:raise ValueError('Historical source changed')
    with np.load(h) as hist,np.load(primary/'inputs.npz') as inputs,np.load(base) as pre:
        genes=pre['genes'];symbols=pre['symbols'];raw=hist['train_y'][:,axis_map(hist['targets'],genes)];x=inputs['train_pilot'];pilot=hist['pilot'];fill=np.nanmedian(hist['train_pilot'],axis=0)
        median=np.nanmedian(raw,axis=0).astype('f4');y=np.where(np.isfinite(raw),raw,median);mean=y.mean(0);ref=np.median(x,axis=0);train,_=standardize(x,x[:1]);yc=y-mean;gram=train.T@train;cross=train.T@yc
        eig,vec=np.linalg.eigh(gram);order=np.argsort(eig)[::-1];eig,vec=eig[order],vec[:,order];diff=x-severity(x,ref,ref);sx,_=standardize(diff,diff[:1]);sdy=y-severity(x,ref,median);sy=sdy.mean(0)
        fitted=dict(genes=genes,symbols=symbols,pilot=pilot,fill=fill,median=median,mean=mean,reference=ref,pilot_mean=x.mean(0),pilot_sd=np.maximum(x.std(0),.035),vec=vec,eig=eig,
                    standardized_history=train,history_effects=y,severity_mean=diff.mean(0),severity_sd=np.maximum(diff.std(0),.035),residual_y_mean=sy,severity_beta=np.linalg.solve(sx.T@sx+100*np.eye(sx.shape[1]),sx.T@(sdy-sy)))
        for k in (8,32,len(eig)):fitted['proj_'+str(k)]=vec[:,:k].T@cross
        top=np.argsort(abs(cross),axis=0)[-10:][::-1].T
        for key,idx in [('top_1',top[:,:1]),('top_5',top[:,:5]),('top_10',top),('published_features_ridge',pre['features'])]:
            fitted[key+'_indices'],fitted[key+'_beta']=fit_sparse(train,yc,idx,max(1.,.04*len(x)))
        for k in ('weights','bins','global_weights','components'):fitted[k]=pre[k]
    param=dest/'parameters.npz';np.savez_compressed(param,**fitted)
    with np.load(primary/'inputs.npz') as q:
        vals=q['test_pilot'][:1].copy();vals[~q['measured_pilot'][:1]]=np.nan
        np.savez_compressed(dest/'example_query.npz',ids=q['ids'][:1],pilot=q['pilot'],fitness=vals)
    layout=Path(__file__).resolve().parents[1];shutil.copyfile(layout/'scripts/predict_pancrispr_landmark.py',dest/'predict_pancrispr_landmark.py');shutil.copyfile(layout/'docs/predict_pancrispr_landmark.md',dest/'README.md')
    pd.DataFrame({'entrez_id':pilot,'historical_median':fill}).to_csv(dest/'pilot.tsv',sep='\t',index=False)
    files=['parameters.npz','example_query.npz','pilot.tsv','predict_pancrispr_landmark.py','README.md'];archive=dest/'l200_project_predictor.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=2) as tar:
        for n in files:tar.add(dest/n,arcname=n)
    receipt=dict(source_project=digest(base),source_history=digest(h),source_patients=len(x),genes=len(genes),landmarks=len(pilot),files={f:digest(dest/f) for f in files},archive_bytes=archive.stat().st_size,archive_sha256=digest(archive),replays={})
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        w=Path(tmp)
        with tarfile.open(archive) as tar:tar.extractall(w)
        for f,sha in receipt['files'].items():
            if digest(w/f)!=sha:raise ValueError('Restored artifact differs')
        for directory in (primary,second):
            with np.load(directory/'inputs.npz') as q,np.load(directory/'project_all.npz') as old:
                values=q['test_pilot'].copy();values[~q['measured_pilot']]=np.nan
                # Reverse every gene and sample to challenge axis assumptions across batches.
                np.savez_compressed(w/'query.npz',ids=q['ids'][::-1],pilot=q['pilot'][::-1],fitness=values[::-1,::-1]);expected={k:v[::-1] for k,v in zip(old['names'],old['forecasts'])}
                subprocess.run([sys.executable,'predict_pancrispr_landmark.py','parameters.npz','query.npz','out.npz','--components'],cwd=w,check=True)
                with np.load(w/'out.npz') as out:
                    np.testing.assert_array_equal(out['ids'],q['ids'][::-1]);np.testing.assert_array_equal(out['genes'],old['genes']);np.testing.assert_array_equal(out['measured_pilot'],q['measured_pilot'][::-1]);d={k:float(np.max(abs(expected[k]-v))) for k,v in zip(out['names'],out['forecasts'])};n=len(out['ids'])
                receipt['replays'][directory.name]=dict(patients=n,component_max_errors=d,max_abs_error=max(d.values()))
                if max(d.values())>2e-5:raise ValueError('Frozen bank differs after restore: '+str(d))
        subprocess.run([sys.executable,'predict_pancrispr_landmark.py','parameters.npz','example_query.npz','single.npz'],cwd=w,check=True)
        with np.load(w/'single.npz') as out,np.load(base) as old:
            delta=float(abs(out['fitness'][0]-old['forecasts'][list(old['names']).index('project'),0]).max());assert delta<2e-5;receipt['singleton_max_abs_error']=delta
    (dest/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt['replays']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);args=p.parse_args()
    with threadpool_limits(3):build(args.root)
