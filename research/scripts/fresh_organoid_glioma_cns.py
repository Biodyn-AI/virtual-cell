"""Fit tissue-specific source models and freeze two selections before the glioma outcome studies."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from fresh_organoid_glioma_score import evaluate
from organoid_trplet import digest
from organoid_trplet_score import axis_map

STUDY='2026-12-05-fresh-glioma'


def group_source(patients,x,y,gb):
    donors=np.unique(patients)
    return (donors,np.stack([x[patients==d].mean(0) for d in donors]),np.stack([y[patients==d].mean(0) for d in donors]),
            np.array([gb[patients==d].any() for d in donors]))


def source_predictions(x,y,query):
    center=x.mean(0);dispersion=x.std(0)
    # Percentile variability can vanish for genes near the detection floor in every source patient.
    scale=np.maximum(dispersion,np.median(dispersion[dispersion>0]) if np.any(dispersion>0) else 1)
    z=(x-center)/scale;q=(query-center)/scale;mean=y.mean(0);outcomes=y-mean
    bank={'static':np.broadcast_to(mean,(len(query),len(mean)))}
    covariance=np.mean(z*outcomes,axis=0);variance=np.mean(z*z,axis=0)
    slope=np.divide(covariance,2*variance,out=np.zeros_like(covariance),where=variance>0)
    bank['own_gene']=mean+q*slope
    eigen,vectors=np.linalg.eigh(z@z.T/z.shape[1])
    cross=q@z.T/z.shape[1]@vectors;axes=vectors.T@outcomes
    for penalty in [.25,1,4,16]:bank[f'ridge_{penalty}']=mean+(cross/(np.maximum(eigen,0)+penalty))@axes
    return bank


def read_source(root):
    base=root/'analyses/2026-11-30-organoid-assay/priors.npz'
    meta=root/'source-archives/organoid-fitness-published/depmap24q4/Model.csv'
    with np.load(base) as b:
        rows=b['lt']=='CNS/Brain';ids=b['line_ids'][rows]
        labels=pd.read_csv(meta,keep_default_na=False).set_index('ModelID').loc[ids,'OncotreeCode'].to_numpy()=='GB'
        x=rankdata(b['lx'][rows],axis=1)/len(b['genes'])
        groups,rx,ry,gb=group_source(b['line_patients'][rows],x,b['ly'][rows].astype(float),labels)
        return groups,rx,ry,gb,b['genes'],ids


def develop(root):
    a=root/'analyses'/STUDY;source=root/'source-archives'/STUDY;out=a/'cns_source.json'
    if out.exists() or any(source.glob('assay_*')):raise ValueError('Historical selection has already run or target outcomes are present')
    donor,x,y,gb,genes,ids=read_source(root)
    # Fix five nearly balanced GB test folds independently of any expression or fitness scores.
    ordered=sorted(donor[gb],key=lambda d:hashlib.sha256(('gb-source-validation:'+d).encode()).hexdigest())
    folds={d:i%5 for i,d in enumerate(ordered)}
    scores={}
    for i in range(5):
        val=np.array([folds.get(d,-1)==i for d in donor])
        for context,subset in [('CNS',np.ones(len(gb),bool)),('GB',gb)]:
            use=subset & ~val
            for name,p in source_predictions(x[use],y[use],x[val]).items():
                metric=evaluate(y[val],p);full=context+'_'+name
                scores.setdefault(full,[]).append(dict(fold=i,donors=donor[val].tolist(),ranking=metric['mean_rho'],ordering=metric['donor_concordance'],pairs=metric['comparable_donor_gene_pairs'],n=len(p)))
    stats={k:{'ranking':float(np.average([m['ranking'] for m in fold],weights=[m['n'] for m in fold])),
              'ordering':float(np.average([m['ordering'] for m in fold],weights=[m['pairs'] for m in fold]))} for k,fold in scores.items()}
    selected={k:max(stats,key=lambda model:stats[model][k]) for k in ('ranking','ordering')}
    base=root/'analyses/2026-11-30-organoid-assay/priors.npz'
    out.write_text(json.dumps(dict(patient_ids=donor.tolist(),model_ids=ids.tolist(),glioblastoma_patients=donor[gb].tolist(),
             source_sha256=digest(base),genecount=len(genes),selected=selected,stats=stats,folds=scores),indent=2)+'\n')
    print(selected,flush=True)


def freeze(root):
    a=root/'analyses'/STUDY;source=root/'source-archives'/STUDY;out=a/'cns_predictions.npz'
    if out.exists() or any(source.glob('assay_*')):raise ValueError('CNS profiles are already frozen or target outcomes are present')
    info=json.loads((a/'cns_source.json').read_text())
    _,x,y,gb,genes,_=read_source(root)
    with np.load(a/'query.npz') as b:
        ids=b['ids'];q=rankdata(b['tpm'][:,axis_map(b['genes'],genes)],axis=1)/len(genes)
    models={}
    for context,subset in [('CNS',np.ones(len(gb),bool)),('GB',gb)]:
        models.update({context+'_'+n:p for n,p in source_predictions(x[subset],y[subset],q).items()})
    selected={'CNS_selected_'+k:models[n] for k,n in info['selected'].items()}
    selected.update({'CNS_training_mean':models['CNS_static'],'GB_training_mean':models['GB_static']})
    np.savez_compressed(out,genes=genes,ids=ids,methods=list(selected),values=np.stack(list(selected.values())).astype('f4'))
    (a/'cns_seal.json').write_text(json.dumps(dict(query_sha256=digest(a/'query.npz'),sha256=digest(out),selection_sha256=digest(a/'cns_source.json'),selected=info['selected']),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['develop','freeze']);p.add_argument('root',type=Path);args=p.parse_args()
    {'develop':develop,'freeze':freeze}[args.stage](args.root)
