"""Forecast a new cell line's 24-hour intracellular lactate isotope distribution."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from scipy.stats import spearmanr

from external_rna_v2 import sha, paired_interval


def isotope_fractions(values):
    """Recognize proportions or percentages; reject missing or badly unbalanced rows."""
    values=np.asarray(values,dtype=float)
    mass=values.sum(axis=1,keepdims=True)
    unit=np.where(mass>2,100.,1.)
    valid=(np.abs(mass/unit-1)<=.05)&(values.min(axis=1,keepdims=True)>=-.01*unit)
    clean=np.maximum(values,0)
    return np.divide(clean,clean.sum(1,keepdims=True),out=np.full_like(clean,np.nan),where=valid)


def decarboxylate(malate):
    """Probability of losing a label equals the number of labels divided by four."""
    labels=np.arange(4)
    return malate[:,:4]*(1-labels/4)+malate[:,1:]*(labels+1)/4


def mix(precursor, fraction):
    weight=np.broadcast_to(np.asarray(fraction), (len(precursor),))[:,None]
    product=precursor*weight
    product[:,0]+=1-weight[:,0]
    return product


def fit_share(precursor, lactate):
    """The weighted median minimizes absolute M+3 prediction error."""
    x=precursor[:,3]
    valid=x>1e-10
    if not valid.any():return 0.
    ratios=lactate[valid,3]/x[valid]
    order=np.argsort(ratios)
    weight=x[valid][order]
    idx=np.searchsorted(np.cumsum(weight),.5*weight.sum())
    return float(np.clip(ratios[order[idx]],0,1))


def simplex(x):
    """Euclidean projection of an unconstrained prediction onto the mass simplex."""
    sorted_x=np.sort(x,axis=1)[:,::-1]
    correction=(np.cumsum(sorted_x,axis=1)-1)/np.arange(1,x.shape[1]+1)
    count=(sorted_x>correction).sum(1)
    return np.maximum(x-correction[np.arange(len(x)),count-1,None],0)


def read_mid(workbook, names, prefix, k):
    source=load_workbook(workbook,read_only=True,data_only=True)
    rows=iter(source['S1_Metabolic_Features'].values)
    header=next(rows)
    columns=[header.index(prefix+'m'+str(i)) for i in range(k)]
    wanted=set(names)
    values={r[0]:[r[j] for j in columns] for r in rows if r[0] in wanted}
    source.close()
    if set(values)!=wanted:raise ValueError('Missing registered IDs')
    return isotope_fractions([values[name] for name in names])


def complete(*arrays):
    return np.logical_and.reduce([np.isfinite(x).all(1) for x in arrays])


def scale_m3(mean_lactate,predicted_m3):
    """A scalar M+3 baseline distributes the other fractions in training proportions."""
    top=np.clip(predicted_m3,0,1)
    remaining=mean_lactate[:3]/sum(mean_lactate[:3])
    return np.column_stack([(1-top[:,None])*remaining,top])


def alternatives(x,y,q,timed):
    # Feature blocks are 24 h malate, then optionally 6 h malate and 6 h lactate.
    current, incoming=decarboxylate(x[:,:5]),decarboxylate(q[:,:5])
    w=fit_share(current,y)
    pred=mix(incoming,w)
    yield 'carbon_mixing',0.,pred
    yield 'uncoupled_mixing',0.,np.tile(mix(current,w).mean(0),(len(q),1))
    mean=y.mean(0)
    yield 'training_mean',0.,np.tile(mean,(len(q),1))
    yield 'training_median',0.,np.tile(simplex(np.median(y,axis=0)[None,:])[0],(len(q),1))
    xm=current[:,3];qm=incoming[:,3];delta=xm-xm.mean()
    slope=(delta@(y[:,3]-mean[3]))/(delta@delta+1e-12)
    yield 'affine_m3',0.,scale_m3(mean,mean[3]+slope*(qm-xm.mean()))
    mu=x.mean(0);sd=np.maximum(x.std(0),.005)
    a=(x-mu)/sd;b=(q-mu)/sd
    for penalty in (.01,1.,10.,100.):
        slopes=np.linalg.solve(a.T@a+penalty*np.eye(x.shape[1]),a.T@(y-mean))
        yield 'isotope_ridge',penalty,simplex(mean+b@slopes)
    near=np.argsort(np.sum((b[:,None,:]-a[None,:,:])**2,axis=2),axis=1)
    for k in (3,7,15):
        yield 'isotope_neighbors',float(k),y[near[:,:k]].mean(1)
    if timed:
        early_p=decarboxylate(q[:,5:10])[:,3]
        early_y=q[:,10:14]
        yield 'carry_6h',0.,early_y
        personal=np.divide(early_y[:,3],early_p,out=np.full(len(q),w),where=early_p>1e-6)
        personal=np.clip(personal,0,1)
        for part in (0.,.25,.5,.75,1.):
            yield 'early_carbon_mixing',part,mix(incoming,w+part*(personal-w))
            yield 'early_and_mixing',part,part*early_y+(1-part)*pred


def tune(x,y,groups,q,timed):
    losses={}
    for group in np.unique(groups):
        keep=groups!=group
        for name,param,p in alternatives(x[keep],y[keep],x[~keep],timed):
            key=name,param
            losses[key]=losses.get(key,0.)+np.abs(p[:,3]-y[~keep,3]).mean()
    choice={}
    for key in losses:
        name,param=key
        if name not in choice or losses[key]<losses[(name,choice[name])]:
            choice[name]=param
    finals={n:p for n,h,p in alternatives(x,y,q,timed) if choice[n]==h}
    return finals,choice


def freeze(folder, prior):
    wb=folder/'NSCLC_tableS1.xlsx'
    with np.load(folder/'inputs.npz') as data:
        names=data['targets'];patients=data['patient'];pilot=data['pilot']
    # Pilot 24-hour values are the only endpoint rows available to this operation.
    y=read_mid(wb,names[pilot],'LacQ24',4)
    m24=read_mid(wb,names,'MalQ24',5)
    m6=read_mid(wb,names,'MalQ6',5)
    p6=read_mid(wb,names,'LacQ6',4)
    source=json.loads(gzip.decompress(prior.read_bytes()))
    primary=source['glutamine_pyruvate_transfer']['high_lactate']['donor_fraction']
    sensitivity=source['glutamine_pyruvate_transfer']['control']['donor_fraction']
    records={}
    def write(label,gt,pt,preds,extra):
        f=folder/('iso_'+label+'.npz')
        for n,p in preds.items():
            if not np.isfinite(p).all() or p.min() < -1e-8 or not np.allclose(p.sum(1),1):raise ValueError(n+' invalid distribution')
        np.savez_compressed(f,targets=gt,patients=pt,**preds)
        records[label]=dict(rows=len(gt),forecast_sha256=sha(f),**extra)
    use=complete(m24)
    four=decarboxylate(m24[use]);base=mix(four,primary)
    zero=mix(four,0)
    raw={'breast_control':base,'breast_high_lactate':mix(four,sensitivity),'direct_glucose_only':zero,
         'fixed_half':mix(four,.5),'uncoupled_median':np.tile(simplex(np.median(base,axis=0)[None,:])[0],(len(base),1))}
    write('external',names[use],patients[use],raw,dict(control_share=primary,high_lactate_share=sensitivity))
    for timed in (False,True):
        x=np.column_stack([m24,m6,p6]) if timed else m24
        train=complete(x[pilot],y);test=complete(x[~pilot])
        xx=x[pilot][train]; yy=y[train]; qq=x[~pilot][test]
        preds,selected=tune(xx,yy,patients[pilot][train],qq,timed)
        write('timed' if timed else 'local',names[~pilot][test],patients[~pilot][test],preds,
              dict(settings=selected,training_lines=len(xx),training_share=fit_share(decarboxylate(xx[:,:5]),yy)))
    seal={'arms':records,'script':sha(Path(__file__)),'workbook':sha(wb),'prior':sha(prior),'registry':sha(folder/'inputs.npz')}
    (folder/'iso_seal.json').write_text(json.dumps(seal,indent=2)+'\n')


def score(folder):
    seal=json.loads((folder/'iso_seal.json').read_text())
    wb=folder/'NSCLC_tableS1.xlsx'
    if sha(wb)!=seal['workbook'] or sha(Path(__file__))!=seal['script']:raise ValueError('Source or code changed')
    output={}
    for arm,a in seal['arms'].items():
        f=folder/('iso_'+arm+'.npz')
        if sha(f)!=a['forecast_sha256']:raise ValueError('Forecast changed')
        with np.load(f) as bank:
            y=read_mid(wb,bank['targets'],'LacQ24',4)
            valid=complete(y);y=y[valid];groups=bank['patients'][valid]
            methods={};candidate=dict(external='breast_control',local='carbon_mixing',timed='early_carbon_mixing')[arm]
            primary=np.abs(y[:,3]-bank[candidate][valid,3])
            for name in bank.files:
                if name in ('targets','patients'):continue
                p=bank[name][valid]
                error=np.abs(p-y)
                delta=error[:,3]-primary
                paired=[delta[groups==t].mean() for t in np.unique(groups)]
                methods[name]=dict(m3_mae=float(error[:,3].mean()),total_variation=float(.5*error.sum(1).mean()),
                       total_labeled_mae=float(error[:,0].mean()),mean_m3_bias=float((p[:,3]-y[:,3]).mean()),
                       m3_spearman=float(spearmanr(p[:,3],y[:,3]).statistic) if np.ptp(p[:,3])>1e-10 else None,
                       primary_gain_patient_mean=float(np.mean(paired)),gain_95=paired_interval(paired))
            output[arm]=dict(targets=bank['targets'][valid].tolist(),patients=len(np.unique(groups)),metrics=methods,
                          observations=y.tolist(),candidate=candidate)
    (folder/'iso_scores.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['freeze','score'])
    parser.add_argument('folder',type=Path);parser.add_argument('--prior',type=Path)
    args=parser.parse_args()
    if args.mode=='freeze':freeze(args.folder,args.prior)
    else:score(args.folder)
