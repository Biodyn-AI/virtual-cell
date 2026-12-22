"""Freeze every forecast on one donor and target axis, then open the nonlandmark outcomes."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from organoid_adherent_transfer import MATRIX_URL,download
from organoid_recipient_calibration_score import weighted_correlation
from organoid_trplet import digest
from organoid_trplet_score import axis_map
from organoid_weke_score import paired
from pancrispr_landmark_data import STUDY
from pancrispr_matched_library import SECOND


def output_fit(x,y):
    """Use exactly the observed historic patient pairs for each target's calibration."""
    if x.shape!=y.shape or x.ndim!=2:raise ValueError('Historical target and prediction axes differ')
    x=np.asarray(x,float);y=np.asarray(y,float);ok=np.isfinite(x)&np.isfinite(y);n=ok.sum(0)
    if not (n>=2).all():raise ValueError('Fewer than two historical observations for a target')
    mx=np.where(ok,x,0).sum(0)/n;my=np.where(ok,y,0).sum(0)/n
    xc=np.where(ok,x-mx,0.);yc=np.where(ok,y-my,0.);ss=(xc*xc).sum(0);cov=(xc*yc).sum(0)
    pooled=np.clip(cov.sum()/ss.sum(),0,2);ridge=40*np.median((ss/(n-1))[ss>0]);slope=np.clip((cov+ridge*pooled)/(ss+ridge),0,2)
    return dict(offset=np.nanmedian(np.where(ok,y-x,np.nan),axis=0),center_y=np.nanmedian(np.where(ok,y,np.nan),axis=0),center_x=np.nanmedian(np.where(ok,x,np.nan),axis=0),slope=slope)


def calibrations(q,fit):
    return {'native':q,'offset':q+fit['offset'],'affine40':fit['center_y']+fit['slope']*(q-fit['center_x'])}


def freeze(root,cohort):
    primary=root/'analyses'/STUDY;study=root/'analyses'/cohort;sources={}
    seal=study/'global_seal.json'
    if seal.exists():raise FileExistsError('Cohort comparison already frozen')
    def check(folder,filename,record,key='forecast_sha256'):
        f=folder/filename;h=digest(f);receipt=json.loads((folder/record).read_text());
        if h!=receipt[key]:raise ValueError('Changed forecast: '+str(f))
        sources[str(f.relative_to(root))]=h;return f
    project_path=check(study,'project_all.npz','project_all_seal.json');paired_path=check(primary,'paired_project.npz','paired_project.json');params_path=check(primary,'paired_parameters.npz','paired_query.json','parameters_sha256')
    query_path=check(primary,'paired_query.npz','paired_query.json','paired_query_sha256')
    hist_path=check(primary,'history.npz','roster_seal.json','history_sha256')
    rfpath=check(study,'refit.npz','refit_seal.json')
    learned=check(primary,'control_fit_equal_votes.npz','control_fit_equal_votes_seal.json')
    stems=['authored','authored_native_units'];verified={}
    for folder in dict.fromkeys([primary,study,primary/'paired-forests']):
        for stem in stems: verified[folder,stem]=check(folder,stem+'.npz',stem+'.json')
    with np.load(project_path) as proj,np.load(params_path) as par,np.load(query_path) as combined,np.load(rfpath) as rf:
        ids=proj['ids'];patients=proj['patients'];tissues=proj['tissue'];idx=axis_map(combined['ids'],ids);libs=axis_map(par['libraries'],combined['library'][idx]);genes=proj['genes'];covered=par['genes'][par['eligible']];genes=genes[np.isin(genes,covered)&np.isin(genes,rf['genes'])]
        for file in verified.values():
            with np.load(file) as predictions:genes=genes[np.isin(genes,predictions['genes'])]
        if len(genes)<5000:raise ValueError('Too few common targets for all competitors')
        pc=axis_map(par['genes'],genes);shift=par['shift'][np.ix_(libs,pc)];center=par['medians'][np.ix_(libs,pc)];methods={};budgets={}
        def save(name,values,budget):
            if values.shape!=shift.shape or not np.isfinite(values).all():raise ValueError('Invalid forecast '+name)
            if name in methods:raise ValueError('Duplicated forecast '+name)
            methods[name]=np.asarray(values,dtype='f4');budgets[name]=budget
        def add_method(name,raw,translated):
            save(name,raw,'historical');save(name+'__output_shift',raw+shift,'matched_library');save(name+'__both_shifts',translated+shift,'matched_library');save(name+'__half_local',(translated+shift+center)*.5,'matched_library')
        local=par['local'];
        for name,values in zip(par['local_names'],local):save(name,values[np.ix_(idx,pc)],'matched_library')
        save('local_median',center,'matched_library')
        with np.load(learned) as controls:
            rows=axis_map(controls['ids'],ids);columns=axis_map(controls['genes'],genes)
            for name,p in zip(controls['methods'],controls['predictions']):save(name,p[np.ix_(rows,columns)],'matched_library')
        with np.load(paired_path) as transformed:
            ti=axis_map(transformed['ids'],ids);cols=axis_map(proj['genes'],genes);tc=axis_map(transformed['genes'],genes);raw=proj['forecasts'];other=transformed['forecasts'];fi=axis_map(transformed['names'],proj['names'])
            for i,name in enumerate(proj['names']):add_method(name,raw[i][:,cols],other[fi[i]][np.ix_(ti,tc)])
        with np.load(hist_path) as h: hist_y=h['train_y'][:,axis_map(h['targets'],genes)];ntrain=len(h['patients'])
        for stem in stems:
            with np.load(verified[primary,stem]) as original:
                x=original['predictions'][:ntrain,axis_map(original['genes'],genes)];fit=output_fit(x,hist_y)
            with np.load(verified[study,stem]) as saved:
                q=saved['predictions'][:,axis_map(saved['genes'],genes)];q=q[ntrain:] if cohort==STUDY else q
            with np.load(verified[primary/'paired-forests',stem]) as changed:q2=changed['predictions'][np.ix_(idx,axis_map(changed['genes'],genes))]
            for end,forecast in calibrations(q,fit).items():add_method('goloco_'+stem+'_'+end,forecast,calibrations(q2,fit)[end])
        ri=axis_map(rf['ids'],ids);rc=axis_map(rf['genes'],genes);add_method('refit_published_RF',rf['predictions'][np.ix_(ri,rc)],rf['paired_predictions'][np.ix_(ri,rc)])
    dest=study/'global_forecasts.npz';np.savez_compressed(dest,genes=genes,ids=ids,patients=patients,tissues=tissues,methods=np.array(list(methods)),budgets=np.array(list(budgets.values())),forecasts=np.stack(list(methods.values())))
    info=dict(utc=datetime.now(timezone.utc).isoformat(),forecast_sha256=digest(dest),genes=len(genes),patients=len(patients),methods=len(methods),budget_counts={n:list(budgets.values()).count(n) for n in set(budgets.values())},sources=sources,primary='project',matched_candidate='project__both_shifts')
    seal.write_text(json.dumps(info,indent=2)+'\n')


def acquire(root,cohort):
    study=root/'analyses'/cohort;source=root/'source-archives'/cohort;seal=study/'global_seal.json';dest=study/'held.npz'
    if dest.exists():raise FileExistsError('Held outcomes already stored')
    for c in (STUDY,SECOND):
        other=root/'analyses'/c
        if digest(other/'global_forecasts.npz')!=json.loads((other/'global_seal.json').read_text())['forecast_sha256']:raise ValueError('Both cohorts must be frozen before scoring')
    with np.load(study/'global_forecasts.npz') as b:genes=b['genes'];ids=b['ids']
    with np.load(study/'inputs.npz') as pilot:
        if set(genes)&set(pilot['pilot']):raise ValueError('Pilot genes entered the held panel')
    values=download(source/'nonlandmark-official-responses',ids.tolist(),[{'id':i} for i in genes],MATRIX_URL)
    np.savez_compressed(dest,genes=genes,ids=ids,observed=values)
    (study/'held_receipt.json').write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),sha256=digest(dest),seal_sha256=digest(seal),request_manifest_sha256=digest(source/'nonlandmark-official-responses/requests.json')),indent=2)+'\n')


def ranking(y,p):
    rho=[];hits=[];depleted=[]
    for obs,forecast in zip(y,p):
        good=np.isfinite(obs);v=obs[good];q=forecast[good];a=rankdata(v);b=rankdata(q)
        rho.append(np.corrcoef(a,b)[0,1] if b.std()>1e-12 else 0.)
        nominal=np.argsort(q,kind='stable')[:100];actual=np.argsort(v,kind='stable')[:100]
        hits.append(len(set(nominal)&set(actual)));depleted.append(int((v[nominal]<-.5).sum()))
    return float(np.mean(rho)),int(sum(hits)),int(sum(depleted))


def score(root,cohort):
    study=root/'analyses'/cohort;sealed=json.loads((study/'global_seal.json').read_text());measure=json.loads((study/'held_receipt.json').read_text())
    if digest(study/'global_forecasts.npz')!=sealed['forecast_sha256'] or digest(study/'held.npz')!=measure['sha256'] or digest(study/'global_seal.json')!=measure['seal_sha256']:raise ValueError('Inputs no longer match scoring receipts')
    with np.load(study/'held.npz') as obs,np.load(study/'global_forecasts.npz') as bank:
        np.testing.assert_array_equal(bank['ids'],obs['ids']);np.testing.assert_array_equal(bank['genes'],obs['genes']);y=obs['observed'];t=bank['tissues'];patients=bank['patients'];names=bank['methods'];budgets=bank['budgets'];metrics={};losses={}
        for n,p in zip(names,bank['forecasts']):
            e=np.nanmean(abs(p.astype(float)-y),axis=1);losses[n]=e;w=np.ones((1,len(e)));rho,top,hits=ranking(y,p)
            metrics[n]=dict(mae=float(e.mean()),by_donor=e.tolist(),mean_donor_spearman=rho,top100_matches=top,top100_depleted=hits,centered=float(weighted_correlation(y,p,np.zeros(len(e)),w)[0]),within_tissue=float(weighted_correlation(y,p,t,w)[0]))
    draws=np.random.default_rng(81572).integers(0,len(patients),(10000,len(patients)));selection={}
    for label,mask,candidate in [('historical',budgets=='historical',sealed['primary']),('matched_library',np.ones(len(names),bool),sealed['matched_candidate']),('control_trained',np.ones(len(names),bool),'control_fitted')]:
        rivals=[n for n in names[mask] if n!=candidate];allnames=[candidate]+rivals;best=min(rivals,key=lambda n:metrics[n]['mae']);by_tissue={}
        for tissue in sorted(set(t)):
            keep=t!=tissue;other=min(rivals,key=lambda n:losses[n][keep].mean());by_tissue[tissue]=dict(donors=int(keep.sum()),best=other,mae=float(losses[candidate][keep].mean()),gain=float((losses[other][keep]-losses[candidate][keep]).mean()))
        macro={n:float(np.mean([losses[n][t==lineage].mean() for lineage in np.unique(t)])) for n in allnames}
        selection[label]=dict(candidate=candidate,best=best,ranking=sorted(allnames,key=lambda n:metrics[n]['mae']),paired_gain=paired(losses[candidate],np.stack([losses[n] for n in rivals]),draws),vs_published_RF=paired(losses[candidate],losses['refit_published_RF'],draws),macro_tissue_mae=macro,leave_one_tissue_out=by_tissue,donors_better_than_best=int((losses[candidate]<losses[best]).sum()))
    result=dict(seal=measure['seal_sha256'],nonnumeric_missing=int((~np.isfinite(y)).sum()),measured=int(np.isfinite(y).sum()),genes=y.shape[1],patients=patients.tolist(),tissues=t.tolist(),comparisons=selection,methods=metrics)
    (study/'scores.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['freeze','acquire','score']);p.add_argument('root',type=Path);p.add_argument('--cohort',choices=[STUDY,SECOND],default=STUDY);a=p.parse_args()
    with threadpool_limits(3):{'freeze':freeze,'acquire':acquire,'score':score}[a.stage](a.root,a.cohort)
