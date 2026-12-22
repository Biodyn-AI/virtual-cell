"""Score frozen per-organoid predictions against exact Broad 26Q3 screen identifiers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from organoid_fitness_score import patient_means
from organoid_tissue_response import FIGURE_GENES
from organoid_tissue_response_score import example_truth


def unique_index(names):
    counts=Counter(names)
    return {n:i for i,n in enumerate(names) if counts[n]==1}


def axis(all_names,names):
    index=unique_index(all_names)
    return [index[n] for n in names]


def moments(y,p,groups):
    acc=np.zeros(3)
    for group in np.unique(groups):
        keep=groups==group
        a=y[keep]; b=p[keep]
        ok=np.isfinite(a)
        count=ok.sum(0)
        av=np.nansum(a,axis=0)/np.maximum(count,1)
        bv=np.where(ok,b,0).sum(0)/np.maximum(count,1)
        a=np.where(ok,a-av,0)
        b=np.where(ok,b-bv,0)
        acc+=np.array([(a*b).sum(),(a*a).sum(),(b*b).sum()])
    denom=np.sqrt(acc[1]*acc[2])
    return float(acc[0]/denom) if denom>1e-10 else 0.


def summarize(y,p,tissue):
    delta=np.abs(y-p)
    per_unit=np.nanmean(delta,axis=1)
    return dict(mae=float(np.mean(per_unit)),specificity=moments(y,p,np.zeros(len(y))),
                within_tissue=moments(y,p,tissue),per_unit_mae=per_unit.tolist()),per_unit


def manuscript_check(source,y,ids,screen,genes):
    # Compare data releases directly before interpreting the new release as a
    # prediction of the same experiment. The 94 public averages use all 94.
    meta=pd.read_csv(source/'screen_metadata.csv')
    meta=meta.loc[meta.IsNextGen & meta.PassesQC & meta.ScreenType.eq('3DO') & meta.OncotreeLineage.ne('Other')]
    if len(meta)!=94 or meta.ModelID.duplicated().any() or dict(zip(ids,screen))!=dict(zip(meta.ModelID,meta.ScreenID)):
        raise ValueError('Returned screen IDs do not match all 94 manuscript screen IDs')
    agg=pd.read_csv(source/'organoids_vs_2d_gene_dependency_tests_full.csv')
    agg.index=[re.sub(r' \([0-9]+\)$','',g) for g in agg.Dependency]
    agg=agg.loc[~agg.index.duplicated(keep=False)]
    unambiguous=gene_set(genes)
    names=[g for g in genes if g in agg.index and g in unambiguous]
    cols=axis(genes,names)
    full=y[:,cols]
    keep=(np.isfinite(full).sum(0)==len(ids))&(agg.loc[names,'OrganoidsN'].to_numpy()==len(ids))
    a=full[:,keep].mean(0)
    b=agg.loc[names,'OrganoidsMean'].to_numpy()[keep]
    def compare(a,b):
        ok=np.isfinite(a)&np.isfinite(b)
        return dict(n=int(ok.sum()),correlation=float(np.corrcoef(a[ok],b[ok])[0,1]),
                    mae=float(np.mean(abs(a[ok]-b[ok]))),maximum=float(np.max(abs(a[ok]-b[ok]))))
    figs=[g for g in FIGURE_GENES if g in gene_set(genes)]
    marker=example_truth(source,screen,figs)
    return {'mean_over_94':compare(a,b),'illustrated_measurements':compare(y[:,axis(genes,figs)],marker)}


def gene_set(names):
    return set(unique_index(names))


def benchmark(analyses,source,release,folder,exclude_screens=(),current_donor_map=None):
    directory=analyses/'2026-12-05-organoid-genome-by-patient'
    seal=json.loads((directory/'seal.json').read_text())
    for name,h in seal['files'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=h:raise ValueError('Changed forecast '+name)
    with np.load(directory/'axes.npz') as build:
        genes,ids,tissue,eligible=(build[k] for k in ('genes','ids','tissues','eligible'))
    with np.load(release) as raw:
        raw_ids,screen,rg,y=[raw[k] for k in ('model','screen','symbol','gene_effect')]
        ix=axis(raw_ids,ids)
        y=y[ix].astype(float);screen=screen[ix]
    check=manuscript_check(source,y,ids,screen,rg)
    controls=release.parent/'control_433_gene_mean.npz'
    with np.load(controls) as ctrl:
        if not np.array_equal(ctrl['symbol'],rg) or len(np.unique(ctrl['screen']))!=433:
            raise ValueError('Conventional-cell control panel differs from screen release')
        control_mean=ctrl['mean']
    donor_dir=analyses/'2026-11-30-organoid-published'
    publication=analyses/'2026-12-05-organoid-trplet'
    with np.load(donor_dir/'bridge.npz') as bridge:
        cohort=bridge['br_ids'];group=dict(zip(cohort,bridge['br_group']))
        known_ids=set(cohort[bridge['br_known']])
    if current_donor_map is not None:
        registry=pd.read_csv(current_donor_map).set_index('ManuscriptModelID',verify_integrity=True).loc[ids]
        if not np.array_equal(registry.ScreenID.to_numpy(),screen) or registry.PatientID.isna().any():
            raise ValueError('Current donor registry does not agree with the historical screen roster')
        group=registry.PatientID.to_dict()
        known_ids=set(ids)
    if not set(exclude_screens).issubset(screen):
        raise ValueError('Unrecognized screen in annotation sensitivity')
    model_exclusions=set(ids[np.isin(screen,exclude_screens)])
    cohort=np.array([i for i in cohort if i not in model_exclusions])
    exposure=set(json.loads((publication/'coverage.json').read_text())['identified_source_exposure'])
    mini=set(pd.read_csv(source/'minipool_candidate_classes.csv',usecols=['gene']).gene)
    allowed=(gene_set(rg)&set(genes[eligible]))-mini-set(FIGURE_GENES)
    pubfiles={'trplet':'all_predictions.npz','trplet_source_clean_refit':'scrubbed/all_predictions.npz',
              'sanger_only_svr':'equal_training_predictions.npz','old_same_model':'historical_same_model.npz'}
    common=set(allowed)
    for fname in pubfiles.values():
        with np.load(publication/fname) as z:common&=gene_set(z['genes'])
    author=pd.read_csv(source/'organoids_vs_2d_gene_dependency_tests_full.csv')
    author.index=[re.sub(r' \([0-9]+\)$','',g) for g in author.Dependency]
    author=author.loc[~author.index.duplicated(keep=False)]
    panels={'all_unseen_84':(cohort,allowed),'published_shared_84':(cohort,common),
            'published_unexposed_44':([i for i in cohort if i not in exposure],common),
            'previously_measured_40':([i for i in cohort if i in exposure],common)}
    outcome={'release_sha256':hashlib.sha256(release.read_bytes()).hexdigest(),'release_comparison':check,
             'excluded_mini_library_genes':len(mini),'excluded_screens':list(exclude_screens),'donor_registry':('26Q3' if current_donor_map else 'prior archive'),'panels':{}}
    for pname,(models,possible) in panels.items():
        rr=axis(ids,models)
        valid_symbols=[g for g in genes if g in possible and g in author.index]
        if pname=='previously_measured_40':
            with np.load(publication/pubfiles['old_same_model']) as history:
                available=np.isfinite(history['fitness'][np.ix_(axis(history['ids'],models),axis(history['genes'],valid_symbols))]).all(0)
            valid_symbols=np.array(valid_symbols)[available].tolist()
        block=y[np.ix_(rr,axis(rg,valid_symbols))]
        groups=np.array([group[i] for i in models]);units=np.unique(groups)
        labels=np.array([tissue[rr][groups==u][0] for u in units])
        actual=patient_means(block,groups,units)
        eligible_genes=(np.isfinite(actual).sum(0)>=5)&np.isfinite(author.loc[valid_symbols,'AdherentMean'].to_numpy())&np.isfinite(control_mean[axis(rg,valid_symbols)])
        actual=actual[:,eligible_genes]
        symbols=np.asarray(valid_symbols)[eligible_genes]
        cols=axis(genes,symbols)
        per={};cost={}
        def add_method(n,values):
            pred=patient_means(values,groups,units)
            if not np.all(np.isfinite(pred[np.isfinite(actual)])):raise ValueError(f'Incomplete forecast {n} in {pname}')
            per[n],cost[n]=summarize(actual,pred,labels)
        for fname in seal['files']:
            if fname=='axes.npz':continue
            with np.load(directory/fname) as z:v=z['fitness'][np.ix_(rr,cols)].astype(float)
            add_method(Path(fname).stem,v)
        if pname!='all_unseen_84':
            for n,f in pubfiles.items():
                if n=='old_same_model' and pname!='previously_measured_40':continue
                with np.load(publication/f) as z:
                    p=z['fitness' if n=='old_same_model' else 'p']
                    v=p[np.ix_(axis(z['ids'],models),axis(z['genes'],symbols))].astype(float)
                add_method(n,v)
        for lname,key in [('same_study_433_adherent','AdherentMean'),('same_study_94_organoids','OrganoidsMean')]:
            add_method(lname,np.tile(author.loc[symbols,key].to_numpy(),(len(models),1)))
        add_method('release_433_adherent',np.tile(control_mean[axis(rg,symbols)],(len(models),1)))
        comparisons={}
        w=np.random.default_rng(413).multinomial(len(units),np.full(len(units),1/len(units)),4000)/len(units)
        for n in ['november_transport','centered_patient_mix','broad_ridge_4.0','half_uncentered','trplet','trplet_source_clean_refit']:
            if n not in cost:continue
            delta=cost[n]-cost['centered_patient_mix']
            comparisons[n]={'december_mae_gain':float(delta.mean()),'paired_donor_95':np.quantile(w@delta,[.025,.975]).tolist()}
        outcome['panels'][pname]=dict(models=len(models),analysis_units=len(units),known_donor_units=len({group[i] for i in models if i in known_ids}),
              genes=len(symbols),observations=int(np.isfinite(actual).sum()),methods=per,comparisons=comparisons)
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'genome_by_patient_scores.json').write_text(json.dumps(outcome,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('analyses','source','release','folder'):parser.add_argument(key,type=Path)
    parser.add_argument('--exclude-screens',nargs='*',default=[])
    parser.add_argument('--current-donor-map',type=Path)
    args=parser.parse_args()
    benchmark(args.analyses,args.source,args.release,args.folder,args.exclude_screens,args.current_donor_map)
