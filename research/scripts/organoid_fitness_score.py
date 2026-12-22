"""Evaluate the frozen organoid forecasters and paired uncertainty across patients."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def patient_means(y,patients,ids):
    with np.errstate(invalid='ignore'):
        rows=[]
        for i in ids:
            values=y[patients==i].astype(float)
            counts=np.isfinite(values).sum(0)
            rows.append(np.divide(np.nansum(values,axis=0),counts,
                                  out=np.full(values.shape[1],np.nan),where=counts>0))
    return np.array(rows)


def statistics(y,p,weights,patterns):
    # Subsets of genes sharing an availability mask can be re-centered exactly for every bootstrap.
    error=weights@np.nanmean(np.abs(y-p),axis=1)/weights.sum(1)
    moments=np.zeros((3,len(weights)))
    for genes in patterns:
        valid=np.isfinite(y[:,genes[0]])
        if valid.sum()<2:continue
        w=weights[:,valid];n=w.sum(1)
        a=y[valid][:,genes];b=p[valid][:,genes]
        for row,left,right in ((0,a,b),(1,a,a),(2,b,b)):
            sums=w@(left*right).sum(1)
            correction=np.einsum('bi,ij,bj->b',w,left@right.T,w,optimize=True)
            moments[row]+=sums-np.divide(correction,n,out=np.zeros_like(n),where=n>0)
    denom=np.sqrt(np.maximum(moments[1],0)*np.maximum(moments[2],0))
    cor=np.divide(moments[0],denom,out=np.zeros_like(denom),where=denom>1e-8)
    if np.all(p==p[0]):cor[:]=0
    return error,cor


def score(folder,seal):
    recorded=json.loads(seal.read_text())
    for name,h in recorded['files'].items():
        if hashlib.sha256((folder/name).read_bytes()).hexdigest()!=h:raise ValueError('Changed organoid freeze')
    y=np.load(folder/'org_truth.npy'); limit=4000
    out={}
    for arm in ('rna','pilot'):
        with np.load(folder/('org_'+arm+'.npz')) as bank:
            names=bank['methods'].tolist();ids=sorted(set(bank['patients']))
            target=patient_means(y,bank['patients'],ids)
            if not np.isfinite(target).any(1).all():raise ValueError("Patient has no measurements")
            donor_tissues={i:sorted(set(bank['tissues'][bank['patients']==i]))[0] for i in ids}
            _,pattern=np.unique(np.packbits(np.isfinite(target.T),axis=1),axis=0,return_inverse=True)
            panels=[np.flatnonzero(pattern==i) for i in np.unique(pattern)]
            n=len(ids)
            w=np.vstack([np.ones(n),np.random.default_rng(32109).multinomial(n,[1/n]*n,limit)])
            methods={}; ea=[];ca=[]
            for name,f in zip(names,bank['predictions']):
                p=patient_means(f,bank['patients'],ids)
                if not np.isfinite(p).all():raise ValueError("Nonfinite forecast")
                err,c=statistics(target,p,w,panels)
                ea.append(err);ca.append(c)
                methods[name]=dict(mae=float(err[0]),specificity=float(c[0]),
                       by_tissue={t:float(np.nanmean(np.abs(p-target),axis=1)[
                           [donor_tissues[i]==t for i in ids]].mean()) for t in set(donor_tissues.values())})
        ea,ca=np.array(ea),np.array(ca)
        i=names.index('variance_adaptive_stack')
        other=np.arange(len(names))!=i
        def delta(z):
            return dict(point=float(z[0]),patient_bootstrap_95=np.quantile(z[1:],[.025,.975]).tolist())
        out[arm]=dict(patients=len(ids),gene_count=y.shape[1],organoids=len(y),
                  observed_patient_gene_pairs=int(np.isfinite(target).sum()),
                  possible_pairs=target.size,methods=methods,dominates_every_alternative=bool(
                      ea[i,0]<np.min(ea[other,0])-1e-10 and ca[i,0]>np.max(ca[other,0])+1e-10),
                  strongest_mae=np.array(names)[other][np.argmin(ea[other,0])],
                  strongest_specificity=np.array(names)[other][np.argmax(ca[other,0])],
                  gain_vs_best_mae=delta(ea[other].min(0)-ea[i]),
                  gain_vs_best_specificity=delta(ca[i]-ca[other].max(0)))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('seal',type=Path)
    a=p.parse_args()
    (a.folder/'org_scores.json').write_text(json.dumps(score(a.folder,a.seal),indent=2,allow_nan=False)+'\n')
