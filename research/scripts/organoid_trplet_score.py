"""Score TrPLet and the project models on the same originally eligible genes."""
import argparse
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import binom, false_discovery_control, rankdata

from organoid_fitness_assay_score import correlation, differences
from organoid_fitness_published import BROAD, calibrate, member
from organoid_fitness_score import patient_means, statistics
from organoid_trplet import digest


def axis_map(source, required):
    axis=pd.Index(source)
    if not axis.is_unique: raise ValueError('Duplicate source axis')
    indexes=axis.get_indexer(required)
    if np.any(indexes<0): raise ValueError('Missing labels on the requested axis')
    return indexes


def aligned(x, rows, cols, ids, genes):
    return x[np.ix_(axis_map(rows,ids),axis_map(cols,genes))]


def rank_summary(y,p):
    a=y-y.mean(0)
    b=p-p.mean(0)
    scale=np.linalg.norm(a)*np.linalg.norm(b)
    specificity=float(np.sum(a*b)/scale) if scale>1e-10 else 0.
    return dict(mae=float(np.mean(np.abs(y-p))),specificity=specificity,
                median_gene_spearman=float(np.median([correlation(x,z) for x,z in zip(rankdata(y,axis=0).T,rankdata(p,axis=0).T)])))


def targetwise_gain(observed, forecast, reference):
    """Compare patient errors within each gene with a static Sanger development median."""
    gain = abs(observed - reference) - abs(observed - forecast)
    wins = (gain > 1e-8).sum(axis=0)
    losses = (gain < -1e-8).sum(axis=0)
    # A two-sided paired sign test asks whether the improvement has a consistent sign
    # across held patients. Correct all genes of this method together.
    p = np.minimum(1, 2 * binom.sf(np.maximum(wins, losses) - 1, wins + losses, .5))
    significant = false_discovery_control(p) <= .05
    average = gain.mean(axis=0)
    return dict(lower_mean_error=int((average > 1e-8).sum()),
                higher_mean_error=int((average < -1e-8).sum()),
                tied_mean_error=int((abs(average) <= 1e-8).sum()),
                sign_test_fdr_5pct_lower=int((significant & (wins > losses)).sum()),
                sign_test_fdr_5pct_higher=int((significant & (wins < losses)).sum()))


def resampled_patient_gains(truth, forecasts, reference, resamples=2000,baseline='trplet'):
    """Compare patient-averaged errors and specificity with a fresh rival choice per bootstrap."""
    n=len(truth)
    weights=np.vstack([np.ones(n),np.random.default_rng(6251).multinomial(n,[1/n]*n,resamples)])
    maes=[];spec=[];names=list(forecasts)
    for p in forecasts.values():
        loss,corr=statistics(truth,p,weights,[np.arange(truth.shape[1])])
        maes.append(loss);spec.append(corr)
    loss=np.asarray(maes);corr=np.asarray(spec);r=names.index(reference)
    keep=np.arange(len(names))!=r
    err=loss[keep].min(0)-loss[r]
    rho=corr[r]-corr[keep].max(0)
    def interval(x):return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
    return dict(mae_against_strongest=interval(err),specificity_against_strongest=interval(rho),
                mae_against_comparator=interval(loss[names.index(baseline)]-loss[r]),
                specificity_against_comparator=interval(corr[r]-corr[names.index(baseline)]))


def chromosome_gains(observed, forecasts, chromosomes, candidates, draws=4000):
    """Assess variation across gene blocks while keeping the two observed organoids fixed."""
    assignment = np.asarray(chromosomes)
    canonical = [str(i) for i in range(1, 23)] + ['X', 'Y']
    blocks = [np.flatnonzero(assignment == chromosome) for chromosome in canonical]
    blocks = [indices for indices in blocks if len(indices)]
    sizes = np.asarray([len(indices) for indices in blocks])
    weights = np.vstack([np.ones(len(blocks)),
                         np.random.default_rng(6253).multinomial(len(blocks),
                             [1 / len(blocks)] * len(blocks), draws)])
    observed_sign = np.sign(observed[1] - observed[0])
    active = np.array([np.sum(observed_sign[indices] != 0) for indices in blocks])
    mae, direction = [], []
    for prediction in forecasts.values():
        error = abs(prediction - observed).mean(axis=0)
        predicted_sign = np.sign(prediction[1] - prediction[0])
        correct = ((observed_sign == predicted_sign) + .5 * (predicted_sign == 0)) * (observed_sign != 0)
        mae.append((weights @ [error[i].sum() for i in blocks]) / (weights @ sizes))
        total = weights @ active
        direction.append(np.divide(weights @ [correct[i].sum() for i in blocks], total,
                                   out=np.full(total.shape, np.nan), where=total > 0))
    mae, direction = np.asarray(mae), np.asarray(direction)
    records = {}
    for candidate in candidates:
        ix = list(forecasts).index(candidate)
        rivals = np.arange(len(forecasts)) != ix
        gain = np.min(mae[rivals], axis=0) - mae[ix]
        rank_gain = direction[ix] - np.max(direction[rivals], axis=0)
        records[candidate] = dict(mae=[gain[0], *np.quantile(gain[1:], [.025, .975])],
                                  direction=[rank_gain[0], *np.nanquantile(rank_gain[1:], [.025, .975])])
    return dict(genes=int(sizes.sum()), chromosomes=len(blocks), methods=records)


def bank(folder,name,field='forecast_sha'):
    freeze=json.loads((folder/name).read_text())
    path=folder/'forecast.npz'
    if digest(path)!=freeze[field]:raise ValueError('Changed frozen forecast '+str(path))
    with np.load(path) as a:return {k:a[k] for k in a.files}


def project_banks(studies):
    first=bank(studies/'2026-11-30-organoid-assay','assay_seal.json')
    second=bank(studies/'2026-12-05-organoid-deviations','seal.json')
    for axis in ['native','genes','eligible','mean_ids']:
        if not np.array_equal(first[axis],second[axis]):raise ValueError('Project banks have different axes: '+axis)
    labels=[];means=[];singles=[]
    for release,b in [('nov30',first),('dec05',second)]:
        for n,m,p in zip(b['methods'],b['mean'],b['single']):
            if n in labels:
                j=labels.index(n)
                if np.allclose(means[j],m,atol=2e-6) and np.allclose(singles[j],p,atol=2e-6):
                    continue
                # Both releases include tuned predictors with the same descriptive name.
                n=release+'_'+n
            labels.append(n);means.append(m);singles.append(p)
    return first,labels,np.array(means),np.array(singles)


def forecast_file(folder, phase):
    seal=json.loads((folder/(phase+'_seal.json')).read_text())
    path=folder/seal['file']
    if digest(path)!=seal['sha256']:raise ValueError('Published comparator forecasts changed')
    with np.load(path) as a:
        return a['genes'],a['group'],a['ids'],a['p']


def evaluate(studies,src,folder,phase,orgseal,full_fixed=False):
    base=folder/'fixed' if full_fixed else folder
    genes,groups,ids,p=forecast_file(base,phase)
    source_ref='clean_fixed_rbf' if full_fixed else 'trplet'
    org=studies/'2026-11-30-organoid-fitness'
    with np.load(org/'org_inputs.npz') as data, np.load(studies/'2026-11-30-organoid-assay/priors.npz') as train:
        eligible=np.isin(data['patient'][~data['held']],train['org_patients'])
        sg_dev=data['ids'][~data['held']][eligible]
        sg_ids=data['ids'][data['held']]
        sg_patients=data['patient'][data['held']]
        fit_truth=data['y'][eligible][:,axis_map(data['genes'],genes)]
    variants={source_ref:p}
    if not full_fixed:
        alternatives=[('scrubbed','clean_refit_author_settings')]
        if phase=='panel':
            alternatives.append(('fixed','clean_fixed_rbf'))
        for directory,label in alternatives:
            gg,_,ii,pp=forecast_file(folder/directory,phase)
            variants[label]=aligned(pp,ii,gg,ids,genes)
    for name,prediction in list(variants.items()):
        variants[name+'_sanger_calibration']=calibrate(
            aligned(prediction,ids,genes,sg_dev,genes),fit_truth,prediction)
    equal_genes, _, equal_ids, equal_forecasts = forecast_file(folder, 'equal_training')
    variants['sanger_same_training_rbf'] = aligned(equal_forecasts, equal_ids, equal_genes, ids, genes)
    coverage=json.loads((folder/'coverage.json').read_text())
    exposure=set(coverage['identified_source_exposure'])
    with np.load(folder/'historical_same_model.npz') as data:
        prior_scores=data['fitness'];prior_ids=data['ids'];prior_genes=data['genes']
    b,names,means,singles=project_banks(studies)
    broad_ids=b['mean_ids'];mini_ids=b['native']
    cats=pd.read_csv(src/'minipool_candidate_classes.csv').set_index('gene').category
    annotation=pd.read_csv(src/'Homo_sapiens.gene_info.gz',sep='\t',usecols=['Symbol','chromosome'])
    chromosomes=annotation.drop_duplicates('Symbol',keep=False).set_index('Symbol').chromosome
    mini=pd.read_csv(src/'minipool_chronos_gene_effects.csv',index_col=0)
    native_columns=[n.split('-')[1].lstrip('0')+'_Org_Nat_SF_Dome' for n in mini_ids]
    repeat=pd.read_csv(src/'minipool_vs_genomewide_screen_table.csv').pivot(index='DepMap ID',columns='Gene',values='Genome-wide Dependency').loc[mini_ids]
    aggregate=pd.read_csv(src/'organoids_vs_2d_gene_dependency_tests_full.csv')
    aggregate.index=[re.sub(r' \([0-9]+\)$','',x) for x in aggregate.Dependency]
    aggregate=aggregate.loc[~aggregate.index.duplicated(keep=False)]
    original_lock=json.loads(orgseal.read_text())['files']
    if digest(org/'org_rna.npz')!=original_lock['org_rna.npz']:raise ValueError('Sanger forecast changed')
    with np.load(org/'org_rna.npz') as c:
        sg_names=c['methods'].tolist();sg_genes=c['genes'];sg_forecast=c['predictions']
        if not np.array_equal(c['patients'],sg_patients):raise ValueError('Sanger patient order differs')
    sg_truth=np.load(org/'org_truth.npy')
    subjects=sorted(set(sg_patients))
    sets={'mini_all':np.isin(genes,cats.index),'mini_test':np.isin(genes,cats[cats.eq('Test_gene')].index),
          'mini_positive':np.isin(genes,cats[cats.eq('Positive_control')].index),
          'mini_negative':np.isin(genes,cats[cats.eq('Negative_control')].index)}
    if phase in ('genome','all'):sets={'supported_genes':np.ones(len(genes),bool)}
    report={'source_training_organisms':'human cells','assays':{},'primary_comparator':source_ref,
            'source_training_overlap_broad94':sorted(exposure & set(broad_ids))}
    for panel,which in sets.items():
        subset=genes[which & np.isin(genes,b['genes'][b['eligible']])]
        if not len(subset):continue
        row={}
        if panel.startswith('mini'):
            qs=subset[np.isin(subset,mini.columns)]
            for label,shared in [('mini',qs),('mini_repeat',qs[np.isin(qs,repeat.dropna(axis=1).columns)])]:
                actual=mini.loc[native_columns,shared].to_numpy()
                forecasts={k:v[:,axis_map(b['genes'],shared)] for k,v in zip(names,singles)}
                forecasts.update({k:aligned(v,ids,genes,mini_ids,shared) for k,v in variants.items()})
                if set(mini_ids)<=set(prior_ids):
                    forecasts['historical_same_cell_23Q2_reference']=aligned(prior_scores,prior_ids,prior_genes,mini_ids,shared)
                if label=='mini_repeat':forecasts['measured_genomewide_reference']=repeat.loc[:,shared].to_numpy()
                row[label]=dict(genes=len(shared),ids=mini_ids.tolist(),methods={k:differences(actual,v) for k,v in forecasts.items()})
                if label=='mini' and panel=='mini_test':
                    # The prior source measurements are available in both pancreatic models.
                    # Keep unrestricted and query-excluded training budgets in separate analyses.
                    rna={n:v for n,v in forecasts.items() if not n.endswith('_reference')}
                    clean={n:v for n,v in rna.items() if not n.startswith(('trplet','clean_refit_author_settings'))}
                    names_to_check=['half_uncentered','centered_patient_mix','shared_deviations','clean_fixed_rbf']
                    row[label]['chromosome_gain_sensitivity']={
                        budget:chromosome_gains(actual,methods,chromosomes.reindex(shared).to_numpy(),
                                                [n for n in names_to_check if n in methods])
                        for budget,methods in [('rna_all',rna),('rna_query_excluded',clean)]}
        shared=subset[np.isin(subset,aggregate.index)]
        truth=aggregate.loc[shared,'OrganoidsMean'].to_numpy()
        if not np.all(aggregate.loc[shared,'OrganoidsN']==len(broad_ids)):raise ValueError('Unexpected organoid mean count')
        fcasts={k:v[axis_map(b['genes'],shared)] for k,v in zip(names,means)}
        fcasts.update({k:aligned(v,ids,genes,broad_ids,shared).mean(0) for k,v in variants.items()})
        fcasts['external_adherent_mean_reference']=aggregate.loc[shared,'AdherentMean'].to_numpy()
        row['broad94_mean']=dict(genes=len(shared),methods={k:dict(mae=float(np.mean(abs(truth-v))),spearman=correlation(rankdata(truth),rankdata(v))) for k,v in fcasts.items()})
        shared=subset[np.isin(subset,sg_genes)]
        col=axis_map(sg_genes,shared)
        truth=patient_means(sg_truth[:,col],sg_patients,subjects)
        fcasts={k:patient_means(v[:,col],sg_patients,subjects) for k,v in zip(sg_names,sg_forecast)}
        fcasts.update({k:patient_means(aligned(v,ids,genes,sg_ids,shared),sg_patients,subjects) for k,v in variants.items()})
        if not np.isfinite(truth).all():raise ValueError('Missing held-patient observation')
        row['sanger_held']=dict(patients=len(subjects),genes=len(shared),methods={k:rank_summary(truth,v) for k,v in fcasts.items()},
                variance_adaptive_stack_gain=resampled_patient_gains(truth,fcasts,'variance_adaptive_stack',baseline=source_ref))
        if panel=='supported_genes':
            row['sanger_held']['per_target_vs_development_median']={
                n:targetwise_gain(truth,v,fcasts['median']) for n,v in fcasts.items()}
        report['assays'][panel]=row
    prior=genes[groups=='prior20']
    if len(prior):
        previous=studies/'2026-11-30-organoid-published'
        freeze=json.loads((previous/'seal.json').read_text())
        if digest(previous/'locked.npz')!=freeze['locked.npz']:raise ValueError('Published comparator supplement changed')
        with np.load(previous/'locked.npz') as lp:
            with zipfile.ZipFile(src/'validation.zip') as archive:
                tab=pd.read_csv(archive.open(member(archive,BROAD+'analysis_results/predictions_outcomes_long.csv')))
            y=tab.pivot(index='ModelID',columns='gene_symbol',values='observed_gene_effect').loc[lp['br_ids'],prior].to_numpy()
            split=len(lp['sg_ids'])
            col=axis_map(lp['genes'],prior)
            sx=aligned(sg_truth,sg_ids,sg_genes,lp['sg_ids'],prior)
            disjoint=~np.isin(lp['br_ids'],list(exposure))
            for name,query,truth,patient,sl,mask in [
                ('sanger_prior',lp['sg_ids'],sx,lp['sg_group'],slice(0,split),np.ones(split,bool)),
                ('broad_prior',lp['br_ids'],y,lp['br_group'],slice(split,None),np.ones(len(y),bool)),
                ('broad_prior_source_disjoint',lp['br_ids'],y,lp['br_group'],slice(split,None),disjoint)]:
                patient=patient[mask];units=sorted(set(patient))
                target=patient_means(truth[mask],patient,units)
                methods={k:patient_means(v[sl][mask][:,col],patient,units) for k,v in zip(lp['methods'],lp['predictions'])}
                methods.update({k:patient_means(aligned(v,ids,genes,query[mask],prior),patient,units) for k,v in variants.items()})
                report[name]=dict(genes=prior.tolist(),samples=int(mask.sum()),groups=len(units),methods={k:rank_summary(target,v) for k,v in methods.items()})
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('studies',type=Path);ap.add_argument('source',type=Path);ap.add_argument('folder',type=Path)
    ap.add_argument('phase',choices=['panel','genome','all']);ap.add_argument('orgseal',type=Path)
    ap.add_argument('--all-fixed-mini',action='store_true')
    a=ap.parse_args()
    o=evaluate(a.studies,a.source,a.folder,a.phase,a.orgseal,full_fixed=a.all_fixed_mini)
    dest=a.folder/'fixed' if a.all_fixed_mini else a.folder
    (dest/(a.phase+'_scores.json')).write_text(json.dumps(o,indent=2,allow_nan=False)+'\n')
