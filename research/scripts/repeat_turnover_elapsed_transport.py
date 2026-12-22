"""Evaluate elapsed-time-aware retention using independent source laboratories only."""
import argparse
import gzip
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from protein_retention_forecast import kinetic
from repeat_turnover_early_retention_yale import WEIGHTS,estimators
from repeat_turnover_early_retention_yale_score import panel
from repeat_turnover_external_data import digest
from repeat_turnover_fibroblast134 import protect


def features(early,latest,t,T):
    missing=np.full(len(early),np.nan)
    return np.column_stack((early,latest,early**(24/t),latest**(24/T),kinetic(early,latest,T,1,missing,t),
                            np.full(len(early),t),np.full(len(early),T),np.isnan(early),np.isnan(latest)))


def training(studies):
    ph=studies/'2026-12-08-repeat-fibroblast-protein132'
    yale=studies/'2026-12-14-fibroblast-early-retention'
    ghent=studies/'2026-12-14-ghent-retention'
    with np.load(yale/'early/philadelphia.npz') as e,np.load(ph/'outcomes/philadelphia.npz') as p:
        genes=e['genes'];np.testing.assert_equal(genes,p['ids'])
        rates={'philadelphia':(features(e['h4'],e['h10'],4,10),p['measured'][:,0])}
        donors={'philadelphia':p['measured'][:,0]}
    with np.load(yale/'early/yale.npz') as e,np.load(yale/'held/measurement.npz') as p:
        np.testing.assert_equal(genes,e['genes']);np.testing.assert_equal(genes,p['genes'])
        landmarks=np.nanmedian(e['values'],axis=2);y=p['by_line']
        rates['yale']=(np.vstack([features(landmarks[:,j,0],landmarks[:,j,1],4,12) for j in range(2)]),y.T.ravel())
        donors['yale']=np.nanmedian(y,axis=1)
    with np.load(ghent/'early/ghent.npz') as e,np.load(ghent/'held/measurement.npz') as p:
        np.testing.assert_equal(genes,e['genes']);np.testing.assert_equal(genes,p['genes'])
        rates['ghent']=(features(*e['fractions'].T,4,12),p['hm'][:,0]);donors['ghent']=p['hm'][:,0]
    fits={}
    pooled=(np.vstack([x for x,y in rates.values()]),np.concatenate([y for x,y in rates.values()]))
    for study,(x,y) in [*rates.items(),('pooled',pooled)]:
        valid=np.isfinite(y)
        for label,model in estimators().items():
            fits[study+'/'+label]=make_pipeline(SimpleImputer(strategy='median'),model).fit(x[valid],y[valid])
    fallback=float(np.median([np.nanmedian(v) for v in donors.values()]))
    donors['equal_donor_mean']=np.nanmean(np.stack(list(donors.values())),axis=0)
    return genes,donors,fits,fallback


def forecast(early,latest,t,T,donors,trained,fallback):
    preds={'recent_rate':kinetic(early,latest,T,1,fallback,t)}
    for w in WEIGHTS[:-1]:preds[f'rate_weight/{w}']=kinetic(early,latest,T,w,fallback,t)
    local=kinetic(early,latest,T,0,np.nan,t)
    preds['persistence']=np.where(np.isfinite(latest),latest,np.where(np.isfinite(early),early,fallback))
    preds['source_constant']=np.full(len(early),fallback)
    preds['early_constant']=np.full(len(early),np.nanmedian(local))
    for name,value in donors.items():
        direct=np.where(np.isfinite(value),value,np.nanmedian(value));preds['donor/'+name]=direct
        preds['early_shift/'+name]=np.clip(direct+np.nanmedian(local-direct),0,1)
    matrix=features(early,latest,t,T)
    for name,model in trained.items():preds[name]=model.predict(matrix).clip(0,1)
    for name in estimators():preds['ensemble/'+name]=np.mean([preds[s+'/'+name] for s in ('philadelphia','yale','ghent')],axis=0)
    return list(preds),np.column_stack(list(preds.values()))


def issue(root,backup,repo):
    if (root/'forecasts/issue.json').exists():raise ValueError('The retrospective transport predictions are already frozen')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);genes,donors,models,fallback=training(root.parent)
    records={};files={}
    for site in ('munich','zurich'):
        pulse=root/'early'/(site+'.npz')
        with np.load(pulse) as f:
            np.testing.assert_equal(f['genes'],genes);early=f['values'];t,T=f['hours'];cultures=f['cultures']
        forecasts=[]
        for i in range(len(cultures)):
            names,values=forecast(early[:,i,0],early[:,i,1],int(t),int(T),donors,models,fallback);forecasts.append(values)
        target=root/'forecasts'/(site+'.npz')
        np.savez_compressed(target,genes=genes,names=np.array(names),values=np.stack(forecasts,axis=1),cultures=cultures)
        records[site]=dict(early=digest(pulse),forecast=digest(target),hours=[int(t),int(T)],cultures=cultures.tolist(),methods=len(names))
        files['early/'+pulse.name]=pulse;files['forecast/'+target.name]=target
    records['previous_receiving_exposure']='Both native 24h endpoints previously observed in other project studies; historical predictor bank excluded.'
    note=root/'forecasts/details.json';note.write_text(json.dumps(records,indent=2)+'\n')
    files.update({'note/details.json':note,'repo/program.py':Path(__file__),'repo/source.py':repo/'scripts/repeat_turnover_elapsed_transport_source.py',
                  'repo/kinetic.py':repo/'scripts/protein_retention_forecast.py','repo/plan.md':repo/'docs/repeat_turnover_elapsed_transport_plan.md'})
    receipt=protect(root,backup,'elapsed_retention_issue',files)
    (root/'forecasts/issue.json').write_text(json.dumps(receipt,indent=2)+'\n');print(records,flush=True)


def score(root,backup,repo):
    receipt=json.loads((root/'forecasts/issue.json').read_text());archive=Path(receipt['snapshot'])
    note=json.loads((archive/'data/note/details.json').read_text());results={};files={'issue/receipt.json':root/'forecasts/issue.json'}
    for site in ('munich','zurich'):
        with np.load(archive/'data/forecast'/(site+'.npz')) as field,np.load(archive/'data/early'/(site+'.npz')) as early,np.load(root/'held'/(site+'.npz')) as observed:
            np.testing.assert_equal(field['genes'],observed['genes']);np.testing.assert_equal(field['cultures'],observed['cultures'])
            names=field['names'].tolist();pred=field['values'];y=observed['values'][:,:,0];eligible=np.isfinite(early['values']).all(axis=2)
            if np.any(~np.isfinite(pred)) or observed['hours'].tolist()!=[24]:raise ValueError('Invalid field or endpoint')
        results[site]=dict(all=panel(y,pred,names,4096),both_early=panel(np.where(eligible,y,np.nan),pred,names,4096))
        files['observed/'+site+'.npz']=root/'held'/(site+'.npz');files['source/'+site+'.json']=root/(site+'_sources.json')
        s=results[site]['all'];print(site,s['line_genes'],s['rank'],s['strongest'],s['gain'],flush=True)
    full=root/'held/scores.json';full.write_text(json.dumps(dict(receipt=receipt,field=note,studies=results),indent=2,allow_nan=False)+'\n')
    output=repo/'results/repeat_turnover_elapsed_transport.json.gz';output.write_bytes(gzip.compress(full.read_bytes(),mtime=0))
    files.update({'result/scores.json':full,'result/compact.json.gz':output})
    proof=protect(root,backup,'elapsed_retention_result',files)
    dest=repo/'results/repeat_turnover_elapsed_transport_recovery.json';dest.write_text(json.dumps(proof,indent=2)+'\n')
    (root/'held/result_recovery.json').write_bytes(dest.read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('issue','score'));p.add_argument('root',type=Path);p.add_argument('backup',type=Path);p.add_argument('repo',type=Path)
    opt=p.parse_args();{'issue':issue,'score':score}[opt.stage](opt.root,opt.backup,opt.repo)
