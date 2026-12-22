"""Use an early isotope measurement and carbon-balanced precursor changes to predict late lactate."""
import argparse
import json
from pathlib import Path
import numpy as np
from external_rna_v2 import sha,paired_interval
from metabolic_lactate_isotope import decarboxylate,read_mid,complete,simplex


def delta_share(x,y,intercept,bounded):
    a=x-x.mean() if intercept else x
    b=y-y.mean() if intercept else y
    w=float((a@b)/(a@a+1e-12))
    if bounded:w=float(np.clip(w,0,1))
    return w,float(np.mean(y-w*x)) if intercept else 0.


def shift(early,delta,w,intercept):
    return simplex(early+w*delta+intercept)


def alternatives(x,y,q):
    # The exact predictor blocks are contemporaneous malate, early malate, early lactate.
    dx=decarboxylate(x[:,:5])-decarboxylate(x[:,5:10])
    dq=decarboxylate(q[:,:5])-decarboxylate(q[:,5:10])
    e0=x[:,10:];eq=q[:,10:]
    dy=y-e0
    yield 'carry',0,eq
    yield 'mean_target',0,np.tile(y.mean(0),(len(q),1))
    yield 'common_drift',0,shift(eq,dq,0.,dy.mean(0))
    for bounded,pref in [(True,'carbon'),(False,'unbounded')]:
        for intercept,suffix in [(True,'drift'),(False,'only')]:
            w,_=delta_share(dx[:,3],dy[:,3],intercept,bounded)
            bias=(dy-w*dx).mean(0) if intercept else np.zeros(4)
            yield pref+'_'+suffix,0,shift(eq,dq,w,bias)
    for weight in (0.,.0625,.125,.25,.5,.75,1.):
        yield 'early_shrinkage',weight,(1-weight)*eq+weight*y.mean(0)
        yield 'calibrated_early_shrinkage',weight,simplex((1-weight)*(eq+dy.mean(0))+weight*y.mean(0))
    for small,tag in [(True,'m3'),(False,'full')]:
        a0=x[:,[3,4,8,9,13]] if small else x
        b0=q[:,[3,4,8,9,13]] if small else q
        scale=np.maximum(a0.std(0),.005)
        center=a0.mean(0);a=(a0-center)/scale;b=(b0-center)/scale
        near=np.argsort(np.linalg.norm(b[:,None,:]-a[None,:,:],axis=2),axis=1)
        for k in (3,7,15):
            yield f'{tag}_neighbors',k,y[near[:,:k]].mean(1)
        for penalty in (.01,1.,10.,100.):
            for dest,off,offq in [(y,0,0),(dy,e0,eq)]:
                w=np.linalg.solve(a.T@a+penalty*np.eye(a.shape[1]),a.T@(dest-dest.mean(0)))
                label=tag+('_levels_ridge' if np.isscalar(off) else '_change_ridge')
                yield label,penalty,simplex(offq+dest.mean(0)+b@w)


def forecast(x,y,patients,q):
    losses={}
    for group in np.unique(patients):
        other=patients!=group
        for n,c,p in alternatives(x[other],y[other],x[~other]):
            losses[n,c]=losses.get((n,c),0.)+np.abs(p[:,3]-y[~other,3]).mean()
    setting={}
    for n,c in losses:
        if n not in setting or losses[n,c]<losses[n,setting[n]]:setting[n]=c
    return {n:p for n,c,p in alternatives(x,y,q) if setting[n]==c},setting


def freeze(folder):
    with np.load(folder/'inputs.npz') as b:names,groups,train=b['targets'],b['patient'],b['pilot']
    wb=folder/'NSCLC_tableS1.xlsx';log={}
    for tracer in ['G','Q']:
        x=np.column_stack([read_mid(wb,names,'Mal'+tracer+'24',5),read_mid(wb,names,'Mal'+tracer+'6',5),read_mid(wb,names,'Lac'+tracer+'6',4)])
        y=read_mid(wb,names[train],'Lac'+tracer+'24',4)
        src=complete(x[train],y);qry=complete(x[~train]);sx=x[train][src];sy=y[src]
        predictions,settings=forecast(sx,sy,groups[train][src],x[~train][qry])
        if not all(np.isfinite(p).all() and p.min()>=-1e-9 and np.allclose(p.sum(1),1) for p in predictions.values()):raise ValueError('Invalid prediction')
        path=folder/('delta_'+tracer+'.npz')
        np.savez_compressed(path,targets=names[~train][qry],patients=groups[~train][qry],**predictions)
        dx=decarboxylate(sx[:,:5])-decarboxylate(sx[:,5:10])
        log[tracer]=dict(settings=settings,training=int(src.sum()),held=int(qry.sum()),sha256=sha(path),
                   slope_drift=delta_share(dx[:,3],sy[:,3]-sx[:,13],True,True)[0],
                   slope_only=delta_share(dx[:,3],sy[:,3]-sx[:,13],False,True)[0])
    (folder/'delta_seal.json').write_text(json.dumps(dict(arms=log,script=sha(Path(__file__)),isotope_code=sha(Path(__file__).with_name('metabolic_lactate_isotope.py')),workbook=sha(wb)),indent=2)+'\n')


def score(folder):
    seal=json.loads((folder/'delta_seal.json').read_text());wb=folder/'NSCLC_tableS1.xlsx'
    if (sha(wb)!=seal['workbook'] or sha(Path(__file__))!=seal['script'] or
        sha(Path(__file__).with_name('metabolic_lactate_isotope.py'))!=seal['isotope_code']):raise ValueError('Changed freeze')
    report={}
    for tracer,r in seal['arms'].items():
        f=folder/('delta_'+tracer+'.npz')
        if sha(f)!=r['sha256']:raise ValueError('Changed predictions')
        with np.load(f) as b:
            y=read_mid(wb,b['targets'],'Lac'+tracer+'24',4)
            use=complete(y);y=y[use];groups=b['patients'][use]
            methods={};primary=np.abs(y[:,3]-b['carbon_drift'][use,3])
            for n in b.files:
                if n in ('targets','patients'):continue
                error=np.abs(y-b[n][use]);diff=error[:,3]-primary
                paired=[diff[groups==g].mean() for g in np.unique(groups)]
                methods[n]=dict(m3_mae=float(error[:,3].mean()),tv=float(.5*error.sum(1).mean()),
                       m3_gain=float(np.mean(paired)),gain_95=paired_interval(paired))
            report[tracer]=dict(targets=b['targets'][use].tolist(),patients=len(set(groups)),methods=methods)
    (folder/'delta_scores.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['freeze','score']);p.add_argument('folder',type=Path)
    a=p.parse_args()
    if a.mode=='freeze':freeze(a.folder)
    else:score(a.folder)
