"""Re-apply gene-specific fits and the published TrPLet method to new 2D organoid RNA."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from organoid_adherent_transfer import STUDY, SCREEN
from organoid_recipient_calibration import experts, raw_forecasts
from organoid_trplet import digest
from organoid_trplet_equal_training import scaled_features, predict_targets
from organoid_trplet_score import axis_map


def combine_frozen(bank, weights, strata):
    forecast = np.zeros_like(next(iter(bank.values())), dtype=float)
    for k in np.unique(strata):
        cols=strata==k
        selected=weights[str(k)]
        if abs(sum(selected.values())-1)>2e-6:
            raise ValueError('Frozen weights differ from a convex combination')
        for method,weight in selected.items():
            forecast[:,cols]+=weight*bank[method][:,cols]
    return forecast.astype('f4')


def sanger_expert(root):
    studies=root/'analyses'
    folder=studies/STUDY
    with np.load(folder/'query.npz') as q, np.load(studies/'2026-11-30-organoid-assay/priors.npz') as priors:
        with np.load(studies/'2026-12-05-organoid-recipient-current36/published/forecast.npz') as published:
            targets=published['genes']
        model_genes=priors['genes']
        query=np.log2(1+q['tpm'][:,axis_map(q['genes'],model_genes)]).astype('f4')
        x=np.vstack([query,priors['qx'][:2]])
        labels=np.r_[q['tissues'],priors['qt'][:2]]
        ids=q['ids'];checks=priors['ids'][:2]
        xtrain,xquery=scaled_features(priors['ox'],x,priors['ot'],labels)
        y=priors['oy'][:,axis_map(model_genes,targets)]
    parts=[predict_targets(xtrain,xquery,y[:,k:k+25]) for k in range(0,len(targets),25)]
    p=np.column_stack(parts)
    with np.load(studies/'2026-12-05-organoid-trplet/equal_training_predictions.npz') as z:
        old=z['p'][np.ix_(axis_map(z['ids'],checks),axis_map(z['genes'],targets))]
    np.testing.assert_allclose(p[len(ids):],old,atol=2e-6,rtol=0)
    np.savez_compressed(folder/'sanger_fixed_svr.npz',genes=targets,ids=ids,fitness=p[:len(ids)],sentinel_max_error=np.max(abs(p[len(ids):]-old)))


def finalize(root):
    studies=root/'analyses'; study=studies/STUDY;fit=studies/'2026-12-05-organoid-recipient-current36'
    if (study/'outcome_receipt.json').exists():
        raise ValueError('The held assay was already opened for this freeze')
    seal=json.loads((study/'project_seal.json').read_text())
    if digest(study/'project_forecasts.npz')!=seal['sha256']:
        raise ValueError('The portable genome-wide predictions changed')
    with np.load(study/'query.npz') as q, np.load(fit/'published/forecast.npz') as historical, np.load(fit/'training.npz') as b:
        genes=historical['genes'];ids=q['ids'];cal_ids=b['ids'];groups=b['groups'];units=b['units']
        query=np.log2(1+q['tpm']).astype('f4')
        training=b['train_y'][:,axis_map(b['genes'],genes)]
        nc=len(training);rx=b['expression'];rt=b['tissue'];labels=q['tissues']
        reference=historical['forecasts'][list(historical['methods']).index('registered_ensemble')]
    with np.load(study/'project_forecasts.npz') as base:
        j=axis_map(base['genes'],genes)
        if not np.array_equal(base['ids'],ids):raise ValueError('Project model axis changed')
        methods=base['methods'].tolist();base_bank=dict(zip(methods,base['forecasts'][:,:,j]))
    raw=raw_forecasts(studies,root/'source-archives'/SCREEN,genes,cal_ids,groups,units,True)
    future={k:base_bank['raw_'+k] for k in ['centered_patient_mix','broad_ridge_4.0','broad_neighbors','sanger_ridge_4.0','half_uncentered']}
    for method,variant in [('trplet','canonical'),('clean_trplet','scrubbed')]:
        folder=study/'trplet'/variant
        locked=json.loads((folder/'new_organoid_seal.json').read_text())
        if digest(folder/locked['file'])!=locked['forecast_sha256'] or locked['query_sha256']!=seal['query_sha256']:
            raise ValueError('TrPLet model or query differs from its seal')
        with np.load(folder/locked['file']) as z:
            future[method]=z['p'][np.ix_(axis_map(z['ids'],ids),axis_map(z['genes'],genes))]
    with np.load(study/'sanger_fixed_svr.npz') as z:
        future['sanger_svr']=z['fitness'][np.ix_(axis_map(z['ids'],ids),axis_map(z['genes'],genes))]
    raw_new={k:np.vstack([raw[k][:nc],f]) for k,f in future.items()}
    new=experts(np.vstack([rx[:nc],query]),np.r_[rt[:nc],labels],training,raw_new,np.arange(nc),np.arange(nc,nc+len(ids)))
    scale=raw['centered_patient_mix'].std(0)
    strata=np.searchsorted(np.quantile(scale,[.25,.5,.75]),scale)
    weights=json.loads((fit/'published/seal.json').read_text())['ensemble_weights']['registered_ensemble']
    check=experts(rx,rt,training,{k:raw[k] for k in future},np.arange(nc),np.arange(nc,len(rx)))
    np.testing.assert_allclose(combine_frozen(check,weights,strata),reference,atol=2e-6,rtol=0)
    pred=combine_frozen(new,weights,strata)
    new['specialized_registered']=pred
    control=base_bank['conventional_plus_0']
    for method in ('trplet','clean_trplet','sanger_svr'):
        deviation=future[method]-raw[method][:nc].mean(0)
        for w in (.5,1.):
            new['conventional_'+method+'_'+str(w)]=control+w*deviation
    with np.load(fit/'published/anchor_forecast.npz') as a:
        if not np.array_equal(genes,a['genes']):raise ValueError('Specialized model has different anchor genes')
        for kind in ('433','local'):
            new['specialized_anchor_'+kind]=a['anchor_'+kind]+a['weight_'+kind]*(pred-a['center'])
        for w in (0.,.25,.5,.75,1.):
            new['conventional_specialized_'+str(w)]=control+w*(pred-a['center'])
    bank={**base_bank,**new}
    path=study/'shared_forecasts.npz'
    np.savez_compressed(path,genes=genes,ids=ids,methods=np.array(list(bank)),forecasts=np.array(list(bank.values()),dtype='f4'))
    isozf=json.loads((study/'isozyme_seal.json').read_text())
    if isozf['sha256']!=digest(study/'isozyme_forecasts.npz') or isozf['project_sha256']!=seal['sha256']:
        raise ValueError('Metabolic enzyme predictions differ from their signed inputs')
    files=['query.npz','roster.csv','project_forecasts.npz','shared_forecasts.npz','sanger_fixed_svr.npz',
           'isozyme_forecasts.npz','isozyme_seal.json',
           'trplet/canonical/new_organoid_predictions.npz','trplet/scrubbed/new_organoid_predictions.npz']
    record=dict(utc=datetime.now(timezone.utc).isoformat(),files={fname:digest(study/fname) for fname in files},
                original_44_max_error=float(np.max(abs(combine_frozen(check,weights,strata)-reference))),
                analytic_genes=len(genes),models=len(ids),methods=list(bank))
    (study/'global_seal.json').write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['sanger','seal'])
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    {'sanger':sanger_expert,'seal':finalize}[args.action](args.root)
