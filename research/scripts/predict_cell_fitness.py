"""Apply the fitted cell-line and organoid fitness models to new cells on named gene axes."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

import fitness_transfer_v2 as line
from fitness_transfer_v2_inputs import enzyme_supply
import organoid_fitness as org


def aligned(values,names,required):
    names=list(names)
    lookup={g:i for i,g in enumerate(names)}
    x=np.atleast_2d(values)
    if x.shape[1]!=len(names) or len(lookup)!=len(names) or not set(required)<=lookup.keys():
        raise ValueError("Missing or duplicate gene on query axis")
    result=x[:,[lookup[g] for g in required]]
    if not np.isfinite(result).all():raise ValueError("Nonfinite required input")
    return result


def cell_line(folder,query,paired,method,human2):
    arm='paired' if paired else 'rna'
    with np.load(folder/'inputs.npz',allow_pickle=False) as d:
        genes=d['genes'];train=d['development'];expr=d['expr'][train];y=d['dev'];supply=d['enzyme'][train]
        tpm=aligned(query['tpm'],query['genes'],genes)
        if (tpm<0).any():raise ValueError("Negative TPM")
        new_expr=np.log1p(tpm).astype('f4')
        q=aligned(query['paired'],query['genes'],genes).astype('f4') if paired else new_expr
        proc=aligned(query['processed'],query['genes'],genes).astype('f4') if paired else None
        x=d['paired'][train] if paired else expr
        sp=d['processed'][train] if paired else None
        if method=='registered':
            if human2 is None:raise ValueError("The enzyme-aware candidate requires the pinned Human2 XML")
            import hashlib
            if hashlib.sha256(human2.read_bytes()).hexdigest()!="dc0efd8009a8b680bde7040440f2e3592027dd118833445092ebd8d7bc425ddf":
                raise ValueError("Unexpected Human2 model version")
            qshare,_=enzyme_supply(ET.parse(human2).getroot(),genes,tpm)
            p,_=line.predict(x,y,q,supply,qshare.astype('f4'),expr,new_expr,d['tissues'][train],paired,sp,proc)
            return genes,p['structured_stack']
        # The pooled and two-way models omit the enzyme term. It has no contribution to their predictions.
        b=line.base(x,y,q,supply,np.zeros_like(q),expr,new_expr,paired,sp,proc)
    fit=json.loads((folder/(arm+'_fit.json')).read_text())
    if method=='blend':
        left,right,w=fit['blend']
        return genes,w*b[left]+(1-w)*b[right]
    features=line.calibration_features(b,paired,False)
    return genes,b['median']+features@np.asarray(fit['empirical_stack']['pooled_slopes'])


def organoid(folder,query,pilot,method):
    arm='pilot' if pilot else 'rna'
    fit=json.loads((folder/('org_'+arm+'_fit.json')).read_text())
    with np.load(folder/'org_inputs.npz',allow_pickle=False) as d:
        train=~d['held'];y=d['y'];panel=d['panel'];genes=d['genes']
        tpm=aligned(query['tpm'],query['genes'],genes)
        if (tpm<0).any():raise ValueError("Negative TPM")
        t=query['tissues'].astype(str)
        if t.shape!=(len(tpm),):raise ValueError("Supply one tissue label per query")
        q=aligned(query['pilot_scores'],query['pilot_genes'],genes[panel]) if pilot else None
        b=org.base(d['expr'][train],y,np.log2(1+tpm).astype('f4'),d['tissue'][train],t,panel,q)
    ax=np.ones(len(genes),bool);ax[panel]=False
    if method=='blend':
        left,right,w=fit['selected']
        return genes[ax],(w*b[left]+(1-w)*b[right])[:,ax]
    deviations=np.median(np.abs(y-np.median(y,axis=0)),axis=0)
    levels=np.searchsorted(np.quantile(deviations[ax],[.25,.5,.75]),deviations[ax])
    out=np.zeros((len(tpm),ax.sum()),dtype='f4')
    for j,n in enumerate(fit['base']):
        weights=np.full(ax.sum(),fit['pooled'][j])
        if method=='registered':weights=np.array([g[j] for g in fit['group_weights']])[levels]
        out+=b[n][:,ax]*weights
    return genes[ax],out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['line-rna','line-paired','organoid-rna','organoid-pilot'])
    p.add_argument('fit',type=Path);p.add_argument('query',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--method',choices=['registered','pooled','blend'],required=True)
    p.add_argument('--human2',type=Path)
    a=p.parse_args()
    with np.load(a.query,allow_pickle=False) as q:
        if a.task.startswith('line'):genes,values=cell_line(a.fit,q,a.task=='line-paired',a.method,a.human2)
        else:genes,values=organoid(a.fit,q,a.task=='organoid-pilot',a.method)
    np.savez_compressed(a.output,genes=genes,fitness=values.astype('f4'),method=a.method,task=a.task)
