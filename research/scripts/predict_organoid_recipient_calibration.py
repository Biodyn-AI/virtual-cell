"""Apply the 15,025-gene laboratory-calibrated fitness forecast to a new organoid RNA profile."""
import argparse
import json
from pathlib import Path

import numpy as np

from organoid_fitness_assay import experts as source_experts
from organoid_recipient_calibration import experts,raw_forecasts
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from predict_organoid_assay import predict as historical_predict,read_query


PRIOR_NAMES=('broad_neighbors','broad_ridge_4.0','centered_patient_mix','sanger_ridge_4.0','half_uncentered')


def export(studies,index,folder):
    s=json.loads((folder/'all/seal.json').read_text())
    with np.load(folder/'training.npz') as b:
        g,units,t,y,x,groups,ids=(b[k] for k in ('genes','units','tissue','train_y','expression','groups','ids'))
    with np.load(studies/'2026-11-30-organoid-assay/queries.npz') as b:rna=b['genes']
    raw=raw_forecasts(studies,index,g,ids,groups,units,False)
    original=raw['centered_patient_mix'].std(0)
    bins=np.searchsorted(np.quantile(original,[.25,.5,.75]),original)
    coefficients=s['ensemble_weights']['registered_ensemble']
    names=sorted({n for w in coefficients.values() for n in w})
    weights=np.array([[coefficients[str(k)].get(n,0.) for n in names] for k in range(4)])
    if not np.allclose(weights.sum(1),1.,atol=1e-10):raise ValueError('Exported ensemble coefficients lost mass')
    source_seal=studies/'2026-12-05-organoid-deviations/seal.json'
    dest=folder/'portable_model.npz'
    np.savez_compressed(dest,genes=g,rna_genes=rna,tissue=t[:len(y)],expression=x[:len(y)],outcomes=y,
                        prior_names=PRIOR_NAMES,prior_train=np.stack([raw[n][:len(y)] for n in PRIOR_NAMES]),
                        names=names,weights=weights,bins=bins)
    info=dict(model_sha256=digest(dest),calibration_forecast_sha256=s['sha256'],
              historical_source_sha256=json.loads(source_seal.read_text())['input_sha'],
              historical_deviations_seal_sha256=digest(source_seal))
    anchor_file=folder/'all/anchor_forecast.npz'
    if anchor_file.exists():
        anchor_seal=json.loads((folder/'all/anchor_seal.json').read_text())
        if digest(anchor_file)!=anchor_seal['sha256']:raise ValueError('Changed anchored forecast')
        with np.load(anchor_file) as a:
            if not np.array_equal(a['genes'],g):raise ValueError('Anchors use a different gene panel')
            keys=['genes','center','anchor_433','anchor_local','weight_433','weight_local']
            np.savez_compressed(folder/'portable_anchor.npz',**{k:a[k] for k in keys})
        info['portable_anchor_sha256']=digest(folder/'portable_anchor.npz')
        info['anchored_forecast_sha256']=anchor_seal['sha256']
    (folder/'portable_model.json').write_text(json.dumps(info,indent=2)+'\n')


def historical(studies,query,genes,receipt):
    source=studies/'2026-11-30-organoid-assay'
    dseal=studies/'2026-12-05-organoid-deviations/seal.json'
    if digest(dseal)!=receipt['historical_deviations_seal_sha256']:
        raise ValueError('Historical deviation weights changed')
    source_genes,centered,labels=historical_predict(source,dseal,query,'centered')
    with np.load(source/'priors.npz') as b:
        if not np.array_equal(source_genes,b['genes']):raise ValueError('Changing historical gene axis')
        log_tpm,_=read_query(query,b['genes'])
        broad=source_experts(b['lx'],b['ly'],b['lt'],log_tpm,labels)
        sanger=source_experts(b['ox'],b['oy'],b['ot'],log_tpm,labels)
    lookup=axis_map(source_genes,genes)
    bank=dict(broad_neighbors=broad['neighbors'],**{'broad_ridge_4.0':broad['ridge_4.0'],
              'sanger_ridge_4.0':sanger['ridge_4.0']},centered_patient_mix=centered,
              half_uncentered=(broad['ridge_4.0']+sanger['median'])/2)
    return {n:v[:,lookup].astype('f4').astype(float) for n,v in bank.items()}


def components(studies,folder,query):
    receipt=json.loads((folder/'portable_model.json').read_text())
    path=folder/'portable_model.npz'
    if digest(path)!=receipt['model_sha256']:raise ValueError('Changed portable calibration package')
    with np.load(path) as b:
        rna,labels=read_query(query,b['rna_genes'])
        rows=len(rna)
        if rows==1:
            # Keep singleton queries on the same matrix-multiply path used for training forecasts.
            query=dict(genes=query['genes'],tpm=np.repeat(np.atleast_2d(query['tpm']),2,axis=0),
                       tissues=np.repeat(labels,2))
            rna=np.repeat(rna,2,axis=0);labels=np.repeat(labels,2)
        genes=b['genes']
        new=historical(studies,query,genes,receipt)
        y=b['outcomes'];x=np.vstack([b['expression'],rna]);t=np.r_[b['tissue'],labels]
        raw={n:np.vstack([a,new[n]]) for n,a in zip(b['prior_names'],b['prior_train'])}
        bank=experts(x,t,y,raw,np.arange(len(y)),np.arange(len(y),len(t)))
        names,weights,bins=(b[k] for k in ('names','weights','bins'))
    return genes,{name:value[:rows] for name,value in bank.items()},names,weights,bins,receipt


def predict(studies,folder,query,mode='registered'):
    genes,bank,names,weights,bins,receipt=components(studies,folder,query)
    forecasts=np.stack([bank[n] for n in names])
    fitness=np.einsum('gm,mig->ig',weights[bins],forecasts).astype('f4')
    if mode!='registered':
        if mode not in ('anchored_433','anchored_local'):raise ValueError('Unsupported forecast mode')
        path=folder/'portable_anchor.npz'
        if digest(path)!=receipt['portable_anchor_sha256']:raise ValueError('Changed anchor coefficients')
        kind=mode.split('_')[1]
        with np.load(path) as a:
            if not np.array_equal(a['genes'],genes):raise ValueError('Changed gene axis for anchors')
            fitness=(a['anchor_'+kind]+a['weight_'+kind]*(fitness-a['center'])).astype('f4')
    return genes,fitness


def verify(studies,folder):
    """Replay the sealed receiving forecasts from raw TPM with deliberately reordered gene columns."""
    with np.load(folder/'training.npz') as b:
        held=b['held_models'];groups=b['groups'][axis_map(b['ids'],held)]
    with np.load(folder/'all/forecast.npz') as b:
        ids=held[axis_map(groups,b['units'])]
        targets=b['genes']
        reference={'registered':b['forecasts'][list(b['methods']).index('registered_ensemble')]}
    if (folder/'portable_anchor.npz').exists():
        with np.load(folder/'all/anchor_forecast.npz') as b:
            for kind in ['433','local']:
                key='anchor_'+kind+'_fitted'
                reference['anchored_'+kind]=b['forecasts'][list(b['methods']).index(key)]
    with np.load(studies/'2026-11-30-organoid-assay/queries.npz') as b:
        rows=axis_map(b['ids'],ids)
        query=dict(ids=ids,genes=b['genes'][::-1],tpm=np.exp2(b['expr'][rows,::-1].astype(float))-1,
                   tissues=b['tissue'][rows])
    single={k:(v if k=='genes' else v[:1]) for k,v in query.items()}
    np.savez_compressed(folder/'example_query.npz',**single)
    checks={}
    for mode,expected in reference.items():
        genes,batch=predict(studies,folder,query,mode)
        np.testing.assert_array_equal(genes,targets)
        _,one=predict(studies,folder,single,mode)
        np.testing.assert_allclose(batch,expected,rtol=0,atol=2e-6)
        np.testing.assert_allclose(one,expected[:1],rtol=0,atol=2e-6)
        checks[mode]=dict(max_batch_error=float(abs(batch-expected).max()),
                          max_singleton_error=float(abs(one-expected[:1]).max()))
    receipt=dict(samples=len(ids),genes=len(targets),reverse_gene_axis=True,modes=checks)
    (folder/'portable_full_replay.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='operation',required=True)
    pack=sub.add_parser('export')
    for n in ['studies','index','folder']:pack.add_argument(n,type=Path)
    check=sub.add_parser('verify')
    for n in ['studies','folder']:check.add_argument(n,type=Path)
    run=sub.add_parser('predict')
    for n in ['studies','folder','query','output']:run.add_argument(n,type=Path)
    run.add_argument('--mode',choices=['registered','anchored_433','anchored_local'],default='registered')
    a=parser.parse_args()
    if a.operation=='export':export(a.studies,a.index,a.folder)
    elif a.operation=='verify':verify(a.studies,a.folder)
    else:
        with np.load(a.query) as q:
            genes,fitness=predict(a.studies,a.folder,q,a.mode)
            ids=q['ids'] if 'ids' in q else np.arange(len(fitness)).astype(str)
            if len(set(ids))!=len(fitness):raise ValueError('Duplicated or missing query IDs')
        np.savez_compressed(a.output,genes=genes,ids=ids,fitness=fitness)
