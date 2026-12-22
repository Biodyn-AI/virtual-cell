"""Score precomputed gene rankings against all covered organoid comparators at a fixed budget."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predict_organoid_nomination_v2 import top
from organoid_adherent_score import verify_forecasts
from organoid_fitness_score import patient_means
from organoid_gene_shrinkage_score import dome_data
from organoid_nomination_v2 import ADHERENT, CURRENT, SANGER, STUDY, paired_hits
from organoid_trplet import digest
from organoid_trplet_score import axis_map, forecast_file
from organoid_uncommon_dependency import estimate_probability, top_indices


def strongest_gain(candidate, rivals):
    n=len(candidate); names=list(rivals); all_rivals=np.array(list(rivals.values()))
    draws=np.random.default_rng(998659).multinomial(n,np.full(n,1/n),4000)
    lead=all_rivals.mean(1).argmax(); delta=(draws@candidate-(draws@all_rivals.T).max(1))/n
    return dict(name=names[lead],mean=float(all_rivals[lead].mean()),difference=float(candidate.mean()-all_rivals[lead].mean()),
                ci95=np.quantile(delta,[.025,.975]).tolist(),rank=int(1+(all_rivals.mean(1)>candidate.mean()+1e-12).sum()))


def cohort(studies, folder, name):
    current=studies/CURRENT; adh=studies/ADHERENT; native=studies/SANGER
    with np.load(folder/(name+'.npz')) as z:
        genes=z['genes']; ids=z['ids']; new={k:z[k] for k in z.files if k.endswith(('individual','static'))}
    if name=='adherent':
        verify_forecasts(adh)
        receipt=json.loads((adh/'outcome_receipt.json').read_text())
        if receipt['sha256']!=digest(adh/'outcomes.npz'):raise ValueError('Changed adherent outcome release')
        rows=pd.read_csv(adh/'roster.csv').set_index('ModelID').loc[ids]
        take=rows.primary.to_numpy(); ids=ids[take];groups=rows.PatientID.to_numpy(str)[take]
        labels=rows.tissue.to_numpy(str)[take];new={k:x[take] for k,x in new.items()}
        with np.load(adh/'outcomes.npz') as z:
            y=z['outcomes'][np.ix_(axis_map(z['ids'],ids),axis_map(z['genes'],genes))]
    elif name=='dome':
        y,_,_,_,_=dome_data(studies.parent,genes)
        with np.load(current/'training.npz') as z:
            groups=z['groups'][axis_map(z['ids'],ids)];labels=z['tissue'][axis_map(z['units'],groups)]
    else:
        with np.load(native/'org_inputs.npz') as z, np.load(native/'org_rna.npz') as old:
            ix=axis_map(z['ids'],ids);groups=z['patient'][ix];labels=z['tissue'][ix]
            y=np.load(native/'org_truth.npy')[np.ix_(axis_map(z['ids'][z['held']],ids),axis_map(old['genes'],genes))]
    units=np.unique(groups)
    tissue=np.array([np.unique(labels[groups==u]).item() for u in units])
    if name!='dome':y=patient_means(y,groups,units)
    # dome_data returns already aggregated outcomes in sorted patient order.
    new={k:patient_means(v,groups,units) for k,v in new.items() if name=='sanger' or k.startswith('broad')}
    return genes,ids,groups,units,tissue,y,new


def old_forecasts(studies, cohort_name, shared, ids, groups, units, genes):
    current=studies/CURRENT; adh=studies/ADHERENT; banks={}
    if cohort_name=='adherent':
        full=adh/(('shared' if shared else 'project')+'_forecasts.npz')
        with np.load(full) as z:
            rows=axis_map(z['ids'],ids);col=axis_map(z['genes'],genes)
            for k,v in zip(z['methods'],z['forecasts']):banks[k]=-patient_means(v[np.ix_(rows,col)],groups,units)
    elif cohort_name=='dome':
        for file in ('forecast.npz','anchor_forecast.npz','robustness_forecast.npz'):
            with np.load(current/('published' if shared else 'all')/file) as z:
                rows=axis_map(z['units'],units);col=axis_map(z['genes'],genes)
                for k,v in zip(z['methods'],z['forecasts']):banks[k]=-v[np.ix_(rows,col)]
    else:
        with np.load(current/'sanger_return_components_forecast.npz') as z:
            rows=axis_map(z['ids'],ids);col=axis_map(z['genes'],genes)
            for k,v in zip(z['methods'],z['values']):banks[k]=-patient_means(v[np.ix_(rows,col)],groups,units)
        if shared:
            pub=studies/'2026-12-05-organoid-trplet'
            for label,dirname in [('canonical_trplet',''),('clean_refit_author_settings','scrubbed')]:
                sym,_,models,p=forecast_file(pub/dirname,'all')
                banks[label]=-patient_means(p[np.ix_(axis_map(models,ids),axis_map(sym,genes))],groups,units)
    if shared:
        with np.load(studies/'2026-12-05-weke/forecasts.npz') as w:
            prefix={'adherent':'adherent','dome':'broad','sanger':'sanger'}[cohort_name]
            rows=axis_map(w['ids'],[prefix+'/'+e for e in ids]);col=axis_map(w['genes'],genes)
            for k,v in zip(w['methods'],w['forecasts']):banks['weke_'+k]=-patient_means(v[np.ix_(rows,col)],groups,units)
            if cohort_name=='adherent':
                rows=axis_map(w['shared_ids'],[prefix+'/'+e for e in ids]);col=axis_map(w['shared_genes'],genes)
                for k,v in zip(w['shared_methods'],w['shared_forecasts']):banks['weke_'+k]=-patient_means(v[np.ix_(rows,col)],groups,units)
    return banks


def score(root):
    studies=root/'analyses'; folder=studies/STUDY; seal=json.loads((folder/'seal.json').read_text())
    if any(digest(folder/n)!=h for n,h in seal['files'].items()):raise ValueError('Frozen nomination inputs changed')
    with np.load(folder/'eligibility.npz') as z:full=z['genes'];frequency=z['events']/z['observed']
    with np.load(studies/ADHERENT/'shared_forecasts.npz') as z, np.load(studies/'2026-12-05-weke/forecasts.npz') as w:
        common=np.intersect1d(z['genes'],w['genes'])
    with np.load(studies/'2026-12-05-organoid-gene-shrinkage/training.npz') as z:
        previous_res=z['truth']-z['anchors']-float(z['slope'])*z['deviation'];static_res=z['truth']-z['anchors']
        np.testing.assert_array_equal(z['genes'],full)
    report={}; nomination_archive={}
    for cohort_name in ('adherent','dome','sanger'):
        allgene,ids,groups,units,tissue,y,new=cohort(studies,folder,cohort_name)
        np.testing.assert_array_equal(allgene,full)
        primary=('sanger' if cohort_name=='sanger' else 'broad')+'_individual'
        for shared in (False,True):
            available=np.isfinite(y).all(0) & (np.isin(full,common) if shared else True)
            genes=full[available]; actual=y[:,available]; freq=frequency[available]
            predictions=old_forecasts(studies,cohort_name,shared,ids,groups,units,genes)
            predictions.update({k:v[:,available] for k,v in new.items()})
            split='shared' if shared else 'full';panel={}
            bad=[k for k,p in predictions.items() if not np.isfinite(p).all()]
            if bad: raise ValueError('Nonfinite predictions for '+str(bad))
            # Replay the probability baseline's original continuous tie-break, which can
            # materially matter when only 36 historical event outcomes are available.
            if cohort_name!='sanger':
                point=-predictions['anchored_433' if cohort_name=='adherent' else 'anchor_433_fitted']
                static=-predictions['static_433' if cohort_name=='adherent' else 'anchor_433_0']
                probs={'prior_individual_probability':(estimate_probability(point,previous_res[:,available]),point),
                       'prior_static_probability':(estimate_probability(static,static_res[:,available]),static),
                       'prior_historical_frequency':(np.broadcast_to(freq,point.shape),static)}
            else:probs={}
            for cap in (.5,.25,.1):
                choose=freq<=cap; names=genes[choose]; truth=actual[:,choose]<-.5
                key=cohort_name+'_'+split+'_'+str(round(cap*100)); ranked={k:top(p[:,choose],names) for k,p in predictions.items()}
                ranked.update({k:top_indices(s[:,choose],p[:,choose],names,100) for k,(s,p) in probs.items()})
                hits={k:np.take_along_axis(truth,v,axis=1).sum(1) for k,v in ranked.items()}
                mine=hits[primary]; strongest=strongest_gain(mine/100,{k:v/100 for k,v in hits.items() if k!=primary})
                ablation=primary.replace('individual','static');delta=strongest_gain(mine/100,{ablation:hits[ablation]/100})
                details={k:paired_hits(truth,ranked[k],tissue) for k in {primary,ablation,strongest['name']}}
                panel[str(round(cap*100))]=dict(genes=int(choose.sum()),background=float(truth.mean()),methods=len(hits),primary=primary,
                    hits={k:v.tolist() for k,v in hits.items()},best=strongest,matched_ablation=delta,within_tissue=details)
                nomination_archive[key]=names[ranked[primary]]
            report[cohort_name+'_'+split]=dict(ids=units.tolist(),tissues=tissue.tolist(),available=len(genes),panels=panel)
    with gzip.open(folder/'scores.json.gz','wt') as f:json.dump(report,f,allow_nan=False)
    np.savez_compressed(folder/'nominations.npz',**nomination_archive)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('root',type=Path);score(a.parse_args().root)
