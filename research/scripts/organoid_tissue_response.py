"""Fit tissue contrast forecasts to source tissue means and freeze their held projections."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from organoid_fitness_assay import cell_folds, experts
from organoid_fitness_deviations import patient_means, COMPONENTS

FIGURE_GENES=('ESR1','HNRNPH1','SCD','KRAS','ENO1','ERBB2','PROX1','ELMO2','CDK6')


def reference(y, tissue, query_tissue, statistic):
    values={s:statistic(y[tissue==s],axis=0) for s in np.unique(tissue)}
    fallback=statistic(y,axis=0)
    return np.stack([values.get(s,fallback) for s in query_tissue])


def tissue_weight(first, alternative, observed, tissues, patients):
    # Repeated organoids from a patient count once, and each eligible tissue counts once.
    groups=[tissues==s for s in np.unique(tissues) if len(np.unique(patients[tissues==s]))>=3]
    if len(groups)<2:
        raise ValueError('At least two independent development tissues are required')
    def aggregate(x):
        means=np.stack([patient_means(x[g],patients[g]).mean(0) for g in groups])
        return means-means.mean(0)
    direction=aggregate(alternative)-aggregate(first)
    residual=aggregate(observed)-aggregate(first)
    return float(np.clip(np.sum(direction*residual)/(np.sum(direction**2)+1e-14),0.,1.))


def predict(folder, secondary_dir, output, individual_dir=None):
    with np.load(folder/'priors.npz',allow_pickle=False) as d:
        lx,ly,lt=(d[n] for n in ('lx','ly','lt'))
        x,y,t,patients=(d[n] for n in ('ox','oy','ot','org_patients'))
        q,qt,eligible,ids,genes=(d[n] for n in ('qx','qt','eligible','ids','genes'))
    with np.load(folder/'forecast.npz',allow_pickle=False) as primary:
        weights=primary['weights']
        org_expected=primary['mean'][primary['methods'].tolist().index('variance_weighted_transport')]
    with np.load(secondary_dir/'forecast.npz',allow_pickle=False) as secondary:
        sec_expected=secondary['mean'][secondary['methods'].tolist().index('centered_patient_mix')]
    sec_fit=json.loads((secondary_dir/'seal.json').read_text())
    for file,h in [(folder/'priors.npz',sec_fit['input_sha']),(secondary_dir/'forecast.npz',sec_fit['forecast_sha'])]:
        if hashlib.sha256(file.read_bytes()).hexdigest()!=h:raise ValueError('Input seal changed')
    if len(ids)!=94 or (qt=='Breast').sum()!=14 or (qt=='Pancreas').sum()!=23:
        raise ValueError('Tissue panel does not match the preregistered membership')
    n=len(x); query=np.vstack((x,q));labels=np.r_[t,qt]
    broad=experts(lx,ly,lt,query,labels)
    organ=experts(x,y,t,query,labels)
    ridge=broad['ridge_4.0'];bl=ridge[n:]
    # Reconstruct the frozen candidates for this additional readout on the same samples.
    folds=cell_folds(patients)
    oof=np.empty_like(y)
    for f in np.unique(folds):
        oof[folds==f]=np.median(y[folds!=f],axis=0)
    mean=ridge[:n].mean(0)
    old=mean+(1-weights)*(bl-mean)+weights*(organ['median'][n:]-oof.mean(0))
    variability=np.median(abs(y-np.median(y,axis=0)),axis=0)
    bins=np.searchsorted(np.quantile(variability[eligible],[.25,.5,.75]),variability)
    parts=[np.zeros_like(bl)]
    for bank in (broad,organ):
        for key in COMPONENTS:parts.append(bank[key][n:]-patient_means(bank[key][:n],patients).mean(0))
    w=np.asarray(sec_fit['bin_weights'])
    new=patient_means(ridge[:n],patients).mean(0)+sum(w[bins,i]*v for i,v in enumerate(parts))
    np.testing.assert_allclose(old.mean(0),org_expected,atol=.00005)
    np.testing.assert_allclose(new.mean(0),sec_expected,atol=.00005)
    masks=np.stack([qt==s for s in ('Breast','Pancreas')])
    fig=np.isin(genes, FIGURE_GENES)
    mean_records={};fig_records={}
    individual_files={}
    if individual_dir is not None:
        individual_dir.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(individual_dir/'axes.npz',genes=genes,eligible=eligible,ids=ids,tissues=qt)
    def add(name,pred):
        if individual_dir is not None:
            path=individual_dir/(name+'.npz')
            np.savez_compressed(path,fitness=np.asarray(pred,dtype='f4'))
            individual_files[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        mean_records[name]=np.stack([pred[take].mean(0,dtype=float) for take in masks])
        fig_records[name]=pred[:,fig].astype('f4')
    for origin,bank in [('broad',broad),('sanger',organ)]:
        for key,val in bank.items(): add(origin+'_'+key,val[n:])
    add('november_transport',old);add('centered_patient_mix',new)
    if individual_dir is not None:
        add('half_uncentered',(bl+organ['median'][n:])/2)
        add('half_centered',mean+.5*(bl-mean)+.5*(organ['median'][n:]-oof.mean(0)))
    coefficients={}
    for key,stat in [('mean',np.mean),('median',np.median)]:
        tk=reference(ly,lt,labels,stat)
        weight=tissue_weight(ridge[:n,eligible],tk[:n,eligible],y[:,eligible],t,patients)
        coefficients[key]=weight
        add('broad_full_tissue_'+key,tk[n:])
        add('half_tissue_'+key,(bl+tk[n:])/2)
        add('tissue_weighted_'+key,(1-weight)*bl+weight*tk[n:])
    output.mkdir(exist_ok=True,parents=True)
    file=output/'tissue_forecast.npz'
    np.savez_compressed(file,methods=np.array(list(mean_records)),genes=genes,eligible=eligible,ids=ids,tissues=qt,
                        mean=np.stack(list(mean_records.values())),examples=np.stack(list(fig_records.values())),
                        example_genes=genes[fig],groups=np.array(['Breast','Pancreas']))
    record={'forecast_sha':hashlib.sha256(file.read_bytes()).hexdigest(),'input_sha':sec_fit['input_sha'],
            'coefficients':coefficients,'tissues':{s:len(np.unique(patients[t==s])) for s in np.unique(t)}}
    (output/'tissue_seal.json').write_text(json.dumps(record,indent=2)+'\n')
    if individual_dir is not None:
        individual_files['axes.npz']=hashlib.sha256((individual_dir/'axes.npz').read_bytes()).hexdigest()
        receipt=dict(files=individual_files,source=sec_fit['input_sha'],organoids=len(ids),genes=len(genes))
        (individual_dir/'seal.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['folder','secondary_dir','output']:parser.add_argument(name,type=Path)
    parser.add_argument('--individual-dir',type=Path)
    args=parser.parse_args()
    predict(args.folder,args.secondary_dir,args.output,args.individual_dir)
