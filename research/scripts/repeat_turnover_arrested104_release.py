"""Jointly seal the original and augmented protein forecasts, then score the two physical laboratories."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

from repeat_turnover_arrested104_comparators import CONTROLS,ENGINES
from repeat_turnover_arrested104_inputs import verify_unopened
from repeat_turnover_external_data import digest
from repeat_turnover_multichemistry_fit import TASKS
from repeat_turnover_multichemistry_score import collect,physical_target
from repeat_turnover_sparse_source import save_json,save_npz


NOMINEE='arrested_rate_stack'
ALPHA=.05/(104*105)
ABLATION='arrested_rate_matched_ablation'


def matched_ablation(summary,names,physical_gains):
    """Extract the prespecified ablation from exactly the same bootstrap draws."""
    if not summary['observed']:
        return {'observed':0}
    position=names.index(ABLATION)
    return dict(observed=summary['observed'],gain=summary['all_mae'][ABLATION]-summary['nominee_mae'],
                paired_ci95={unit:interval['paired_ci95'][position] for unit,interval in summary['uncertainty'].items()},
                three_culture_resamples=dict(wins=sum(x>1e-12 for x in physical_gains),
                                             total=len(physical_gains),gains=physical_gains))


def insert(values,query_rows,offset,fallback):
    if len(set(query_rows))!=len(query_rows) or np.any(query_rows<0) or np.any(query_rows>=len(fallback)):
        raise ValueError('Original receiving row indices are not one-to-one')
    if values.ndim!=2 or len(values)!=len(query_rows) or np.asarray(offset).shape!=(len(values),):
        raise ValueError('Partial numerical outputs have the wrong rows')
    if not np.isfinite(values).all():raise ValueError('A genuine forecast is nonfinite')
    combined=np.repeat(fallback[:,None],values.shape[1],axis=1)
    combined[query_rows]=np.clip(values+offset[:,None],0.,1.)
    return combined


def prior_field(study,previous):
    verify_unopened(previous)
    destination=study/'prior_field';models=destination/'models';models.mkdir(parents=True,exist_ok=True)
    for site in ('cambridge','nagoya'):
        needed=[site+'_local.npz']+['models/'+site+'_'+k+'.npz' for k in (*TASKS,'donor_controls')]
        for name in needed:
            target=destination/name;original=previous/name
            if not target.exists():os.link(original,target)
            if digest(target)!=digest(original):raise ValueError('Original predictor field differs')
        collect(destination,site)


def release(study,previous):
    verify_unopened(previous)
    registry=json.loads((study/'source_issuance.json').read_text())
    extra=study/'originals/public';all_sources={};sites={}
    for site,spec in registry['sites'].items():
        names=[];predictions=[]
        with np.load(study/'extended'/(site+'_packet.npz')) as b:
            ids=b['ids'];train=b['train_ids']
        for path in [study/'prior_field/models'/(site+'_issued.npz'),study/'seven'/(site+'_forecast.npz'),study/'extended'/(site+'_forecast.npz')]:
            with np.load(path) as b:
                np.testing.assert_equal(b['ids'],ids)
                names.extend(b['names'].tolist());predictions.append(b['values'])
            all_sources[str(path.relative_to(study))]=digest(path)
        for design,case in spec['cases'].items():
            path=study/'packets'/(site+'_'+design+'.npz')
            if digest(path)!=case['packet']:raise ValueError('Missing signed receiving packet')
            with np.load(path) as packet:
                rows=packet['query_rows'];np.testing.assert_equal(ids[rows],packet['ids'])
                np.testing.assert_equal(ids,packet['all_ids'])
                for engine in (*ENGINES,'conventional'):
                    output=extra/(site+'_'+design+'_'+engine+'.npz');side=output.with_suffix('.json')
                    proof=json.loads(side.read_text())
                    if proof['output']!=digest(output) or proof['packet']!=case['packet'] or proof['held_outcomes_read']!=0:
                        raise ValueError('Changed original model or input')
                    with np.load(output) as b:
                        np.testing.assert_equal(b['ids'],ids[rows]);np.testing.assert_equal(b['train_ids'],packet['train_ids'])
                        labels=b['names'].tolist()
                        if engine=='conventional':np.testing.assert_equal(labels,list(CONTROLS))
                        elif set(labels)!={engine+'/median',engine+('/quantile_average' if engine.startswith('kumo_') else '/mean')}:
                            raise ValueError('Missing published functional')
                        names.extend('augmented/'+design+'/'+t for t in labels)
                        predictions.append(insert(b['values'],rows,packet['offset'],packet['fallback']))
                    all_sources[str(output.relative_to(study))]=digest(output);all_sources[str(side.relative_to(study))]=digest(side)
        values=np.column_stack(predictions)
        if values.shape!=(len(ids),len(names)) or len(names)!=len(set(names)) or NOMINEE not in names:
            raise ValueError('Incomplete, duplicated or invalid scientific field')
        path=study/(site+'_issued.npz')
        save_npz(path,dict(ids=ids,train_ids=train,names=np.array(names),values=values))
        sites[site]=dict(issued=len(ids),methods=len(names),bank=digest(path))
    verify_unopened(previous)
    save_json(study/'numerical_release.json',dict(family=104,alpha=ALPHA,nominee=NOMINEE,sites=sites,sources=all_sources,
              input_registry=digest(study/'source_issuance.json'),registration=digest(study/'registration.md'),held_outcomes_opened=0))


def score(study,previous,post):
    if not (study/'numerical_recovery.json').is_file():raise ValueError('Unverified published field')
    source=json.loads((previous/'scores.json').read_text())
    release=json.loads((study/'numerical_release.json').read_text());annotations=json.loads((previous/'complexes.json').read_text())
    driver=post/'f37_common_genes/remote_score.py'
    spec=importlib.util.spec_from_file_location('external_turnover_remote_score',driver)
    implementation=importlib.util.module_from_spec(spec);spec.loader.exec_module(implementation)
    common=None
    for site in release['sites']:
        with np.load(study/'extended'/(site+'_packet.npz')) as b:
            current=set(b['ids']);common=current if common is None else common&current
    results={}
    for site,entry in release['sites'].items():
        target=previous/(site+'_truth.npz');bank=study/(site+'_issued.npz')
        if digest(target)!=source['sites'][site]['truth_sha256'] or digest(bank)!=entry['bank']:
            raise ValueError('Different original target or issued numerical field')
        with (np.load(bank) as b,np.load(target) as t,np.load(previous/(site+'_local.npz')) as local,
              np.load(study/'extended'/(site+'_packet.npz')) as initial):
            ids=b['ids'];keep=~local['anchor'];np.testing.assert_equal(t['ids'],local['ids']);np.testing.assert_equal(ids,local['ids'][keep])
            np.testing.assert_equal(t['physical'],local['physical']);np.testing.assert_equal(initial['ids'],ids)
            obs=t['late'][keep];value=b['values'];names=b['names'].tolist();covered=np.isfinite(initial['query_rates'])
            views={'all':np.ones(len(ids),bool),'source_covered':covered,'all_accessions_resolved':initial['strict'],
                   'source_absent':~covered,'common_early':np.isin(ids,list(common))}
            report={}
            for scope,mask in views.items():
                part=study/'scored_parts'/(site+'_'+scope+'.json')
                if part.exists():
                    saved=json.loads(part.read_text())
                    if saved['bank']!=entry['bank'] or saved['truth']!=digest(target) or saved['release']!=digest(study/'numerical_release.json'):
                        raise ValueError('Changed partial scoring sources')
                else:
                    summary=implementation.numerical(post/'transport/remote_capacity.py',obs[mask],value[mask],names,ids[mask],
                            local['condition'],local['physical'],annotations,6000,nominee=NOMINEE,alpha=ALPHA)
                    individual={}
                    for i,p in enumerate(t['physical']):
                        subset=mask&np.isfinite(obs[:,i]);loss=np.abs(value[subset]-obs[subset,i,None]).mean(0)
                        individual[p]=dict(observed=int(subset.sum()),mae=dict(zip(names,loss.tolist(),strict=True)))
                    # Exhaust all 27 ordered bootstrap samples of the three genuine cultures.
                    from itertools import product
                    wins=0;margins=[];ablation_gains=[];who=names.index(NOMINEE)
                    for draw in product(range(obs.shape[1]),repeat=obs.shape[1]):
                        physical=physical_target(obs,np.array(draw));subset=mask&np.isfinite(physical)
                        if not subset.any():
                            continue
                        loss=np.abs(value[subset]-physical[subset,None]).mean(0)
                        margin=float(np.delete(loss,who).min()-loss[who]);wins+=int(margin>1e-12);margins.append(margin)
                        ablation_gains.append(float(loss[names.index(ABLATION)]-loss[who]))
                    saved=dict(release=digest(study/'numerical_release.json'),bank=entry['bank'],truth=digest(target),summary=summary,
                               individual_physical=individual,three_culture_resamples=dict(wins=wins,total=len(margins),margins=margins),
                               matched_ablation=matched_ablation(summary,names,ablation_gains))
                    part.parent.mkdir(exist_ok=True,parents=True);save_json(part,saved)
                report[scope]=saved
            results[site]=report
    save_json(study/'scores.json',dict(family=104,alpha=ALPHA,registration=digest(study/'registration.md'),sites=results))


if __name__=='__main__':
    action=sys.argv[1]; paths=[Path(p) for p in sys.argv[2:]]
    if action=='prior':prior_field(*paths)
    elif action=='release':release(*paths)
    elif action=='score':score(*paths)
    else:raise ValueError(action)
