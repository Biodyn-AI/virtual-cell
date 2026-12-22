"""Apply the historical Broad/Sanger assay-transfer forecasts to new, named basal RNA profiles."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from organoid_fitness_assay import cell_folds,experts,ridge_rna
from organoid_fitness_deviations import COMPONENTS,patient_means
from predict_cell_fitness import aligned


def read_query(query,genes):
    tpm=aligned(query['tpm'],query['genes'],genes)
    tissue=np.asarray(query['tissues'],dtype=str)
    if np.any(tpm<0) or tissue.shape!=(len(tpm),) or len(tpm)==0:
        raise ValueError('Provide nonnegative TPM and one tissue label per sample')
    return np.log2(1+tpm).astype('f4'),tissue


def group_contrast(pred,tissue,group_a,group_b):
    if group_a==group_b or not np.any(tissue==group_a) or not np.any(tissue==group_b):
        raise ValueError('A contrast requires two distinct tissues present in the query')
    return pred[tissue==group_b].mean(0,dtype=float)-pred[tissue==group_a].mean(0,dtype=float)


def predict(source,secondary_seal,query,method):
    seal=json.loads(secondary_seal.read_text())
    path=source/'priors.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=seal['input_sha']:raise ValueError('Training input seal mismatch')
    with np.load(path,allow_pickle=False) as d:
        genes=d['genes']
        lx,ly,lt=(d[n] for n in ('lx','ly','lt'))
        x,y,t,patients=(d[n] for n in ('ox','oy','ot','org_patients'))
        eligible=d['eligible']
    q,qt=read_query(query,genes)
    n=len(x);incoming=np.vstack((x,q));labels=np.r_[t,qt]
    if method in ('historical-ridge','november'):
        r=ridge_rna(lx,ly,incoming,[4.])[4.]
        if method=='historical-ridge':return genes,r[n:],qt
        original=json.loads((source/'assay_seal.json').read_text())
        model=source/'forecast.npz'
        if hashlib.sha256(model.read_bytes()).hexdigest()!=original['forecast_sha'] or original['input_sha']!=seal['input_sha']:
            raise ValueError('November fit seal mismatch')
        with np.load(model,allow_pickle=False) as history:
            weights=history['weights']
        # The registered 3D source selected its development median. Its fold mean defines the correction.
        fold=cell_folds(patients)
        oof=np.empty_like(y)
        for f in np.unique(fold):oof[fold==f]=np.median(y[fold!=f],axis=0)
        anchor=r[:n].mean(0)
        return genes,anchor+(1-weights)*(r[n:]-anchor)+weights*(np.median(y,axis=0)-oof.mean(0)),qt
    if method!='centered':raise ValueError('Unknown assay forecast')
    broad=experts(lx,ly,lt,incoming,labels)
    organ=experts(x,y,t,incoming,labels)
    order=['zero']+[prefix+k for prefix in ('broad_','sanger_') for k in COMPONENTS]
    if order!=seal['components']:raise ValueError('Component order changed')
    variability=np.median(abs(y-np.median(y,axis=0)),axis=0)
    bins=np.searchsorted(np.quantile(variability[eligible],[.25,.5,.75]),variability)
    weights=np.asarray(seal['bin_weights'])[bins]
    pred=np.tile(patient_means(broad['ridge_4.0'][:n],patients).mean(0),(len(q),1))
    i=1
    for bank in [broad,organ]:
        for key in COMPONENTS:
            pred+=weights[:,i]*(bank[key][n:]-patient_means(bank[key][:n],patients).mean(0))
            i+=1
    return genes,pred,qt


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source',type=Path);ap.add_argument('secondary_seal',type=Path)
    ap.add_argument('query',type=Path);ap.add_argument('output',type=Path)
    ap.add_argument('--method',choices=['centered','november','historical-ridge'],required=True)
    ap.add_argument('--contrast',nargs=2,metavar=('TISSUE_A','TISSUE_B'))
    args=ap.parse_args()
    with np.load(args.query,allow_pickle=False) as query:
        genes,fitness,labels=predict(args.source,args.secondary_seal,query,args.method)
    output=dict(genes=genes,fitness=fitness,tissues=labels,method=args.method)
    if args.contrast:
        output.update(difference=group_contrast(fitness,labels,*args.contrast),contrast=np.array(args.contrast))
    np.savez_compressed(args.output,**output)
