"""Score sealed organoid forecasts against independent genome-scale and mini-screen results."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def correlation(a,b):
    x=np.asarray(a)-np.mean(a);y=np.asarray(b)-np.mean(b)
    scale=np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.sum(x*y)/scale) if scale>1e-10 else 0.


def directional_score(observed, predicted):
    active=observed!=0
    if not np.any(active):return None
    a=np.sign(observed[active]);b=np.sign(predicted[active])
    return float(np.mean((a==b)+.5*(b==0)))


def differences(observed,predicted):
    if observed.shape!=predicted.shape or observed.shape[0]!=2:
        raise ValueError('Two aligned native donors required for the between-model endpoint')
    obs=observed[1]-observed[0];pred=predicted[1]-predicted[0]
    return dict(mae=float(np.abs(predicted-observed).mean()),by_model_mae=np.abs(predicted-observed).mean(axis=1).tolist(),
                between_model_direction=directional_score(obs,pred),difference_correlation=correlation(obs,pred),
                difference_mae=float(np.abs(pred-obs).mean()),
                within_model_gene_spearman=[correlation(rankdata(a),rankdata(b)) for a,b in zip(observed,predicted)])


def verified_axes(primary, extra):
    for axis in ['genes','eligible','native','mean_ids']:
        if not np.array_equal(primary[axis],extra[axis]):
            raise ValueError('Supplemental forecast axis differs: '+axis)


def benchmark(folder,source,seal,supplement=None):
    receipt=json.loads(seal.read_text())
    for fname,field in [('forecast.npz','forecast_sha'),('priors.npz','input_sha')]:
        if hashlib.sha256((folder/fname).read_bytes()).hexdigest()!=receipt[field]:
            raise ValueError('Changed freeze '+fname)
    with np.load(folder/'forecast.npz') as d:
        genes=d['genes'][d['eligible']]
        means=d['mean'][:,d['eligible']];single=d['single'][:,:,d['eligible']]
        names=d['methods'].tolist();ids=d['native'].tolist();full=d['mean_ids'].tolist()
        if supplement is not None:
            extra_seal=json.loads((supplement/'seal.json').read_text())
            extra_path=supplement/'forecast.npz'
            if (extra_seal['input_sha']!=receipt['input_sha'] or
                    hashlib.sha256(extra_path.read_bytes()).hexdigest()!=extra_seal['forecast_sha']):
                raise ValueError('Supplemental freeze mismatch')
            with np.load(extra_path,allow_pickle=False) as extra:
                verified_axes(d,extra)
                names+=['dec5_'+n for n in extra['methods']]
                means=np.concatenate((means,extra['mean'][:,d['eligible']]))
                single=np.concatenate((single,extra['single'][:,:,d['eligible']]))
    screens=pd.read_csv(source/'screen_metadata.csv')
    chosen=screens.IsNextGen & screens.PassesQC & screens.ScreenType.eq('3DO') & screens.OncotreeLineage.ne('Other')
    if len(full)!=len(set(full)) or set(full)!=set(screens.loc[chosen,'ModelID']):
        raise ValueError('Target organoid IDs differ from the source cohort')

    author=pd.read_csv(source/'organoids_vs_2d_gene_dependency_tests_full.csv')
    author.index=[re.sub(r' \([0-9]+\)$','',s) for s in author.Dependency]
    author=author.loc[~author.index.duplicated(keep=False)]
    common=np.isin(genes,author.index)
    valid=author.loc[genes[common]]
    if not np.isfinite(valid[['OrganoidsMean','AdherentMean']]).all().all() or not (valid.OrganoidsN==len(full)).all():
        raise ValueError('Mismatch between source mean and 94-sample forecast')
    truth=valid.OrganoidsMean.to_numpy();assay_ref=valid.AdherentMean.to_numpy()
    methods={k:v[common] for k,v in zip(names,means)}
    metrics={}
    for key,p in {**methods,'matched_2d_assay_reference':assay_ref}.items():
        metrics[key]=dict(mae=float(np.mean(abs(truth-p))),gene_spearman=correlation(rankdata(truth),rankdata(p)),
                          correlation_after_adherent_reference=correlation(truth-assay_ref,p-assay_ref))
    # Chromosomes define correlated sets of genes. This describes stability over the genome,
    # while the 94-sample aggregate permits no resampling of organoid donors.
    info=pd.read_csv(source/'Homo_sapiens.gene_info.gz',sep='\t',usecols=['Symbol','chromosome']).drop_duplicates('Symbol',keep=False)
    chrom=info.set_index('Symbol').chromosome.reindex(valid.index)
    blocks=[str(i) for i in range(1,23)]+['X','Y']
    by=[np.flatnonzero(chrom.eq(v)) for v in blocks if chrom.eq(v).any()]
    costs=np.array([[np.sum(np.abs(truth[j]-p[j])) for j in by] for p in methods.values()])
    sizes=np.array([len(j) for j in by])
    w=np.random.default_rng(514).multinomial(len(by),[1/len(by)]*len(by),4000)
    weighted=costs@w.T/(w@sizes)
    i=names.index('variance_weighted_transport')
    gain=np.min(np.delete(weighted,i,axis=0),axis=0)-weighted[i]
    out={'mean_94':dict(genes=int(common.sum()),models=len(full),methods=metrics,chromosomes=len(by),
            chromosome_resampled_gene_count=int(sizes.sum()),gain_vs_strongest_chromosome_95=np.quantile(gain,[.025,.975]).tolist())}
    if supplement is not None:
        i=names.index('dec5_centered_patient_mix')
        delta=np.min(np.delete(weighted,i,axis=0),axis=0)-weighted[i]
        out['mean_94']['secondary_gain_vs_strongest_chromosome_95']=np.quantile(delta,[.025,.975]).tolist()
    native=pd.read_csv(source/'minipool_chronos_gene_effects.csv',index_col=0)
    which=[s.split('-')[1].lstrip('0')+'_Org_Nat_SF_Dome' for s in ids]
    if native.index.has_duplicates: raise ValueError('Ambiguous screen')
    categories=pd.read_csv(source/'minipool_candidate_classes.csv').set_index('gene').category
    repeat=pd.read_csv(source/'minipool_vs_genomewide_screen_table.csv')
    genome=repeat.pivot(index='DepMap ID',columns='Gene',values='Genome-wide Dependency').loc[ids]
    published_mini=repeat.pivot(index='DepMap ID',columns='Gene',values='Minipool Dependency').loc[ids]
    for cat in ['all','Test_gene','Positive_control','Negative_control']:
        stages={}
        wanted=categories.index if cat=='all' else categories.index[categories.eq(cat)]
        avail=np.isin(genes,wanted) & np.isin(genes,native.columns)
        for label,mask in [('all_available',avail),('common_with_repeat',avail & np.isin(genes,genome.dropna(axis=1).columns))]:
            chosen=genes[mask]
            y=native.loc[which,chosen].to_numpy()
            if not np.isfinite(y).all(): raise ValueError('Missing mini-library outcome')
            result={k:differences(y,p[:,mask]) for k,p in zip(names,single)}
            if label=='common_with_repeat':
                reference=genome.loc[:,chosen].to_numpy()
                result['same_organoid_genomewide_reference']=differences(y,reference)
                repeat_error=float(np.max(np.abs(y-published_mini.loc[:,chosen].to_numpy())))
            else:repeat_error=None
            stages[label]=dict(genes=len(chosen),models=ids,methods=result,max_difference_between_deposited_mini_versions=repeat_error)
        out['mini_'+cat]=stages
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ['folder','source','seal']:ap.add_argument(field,type=Path)
    ap.add_argument('--supplement',type=Path)
    ap.add_argument('--out',type=Path)
    a=ap.parse_args()
    (a.out or a.folder/'assay_scores.json').write_text(json.dumps(benchmark(a.folder,a.source,a.seal,a.supplement),indent=2,allow_nan=False)+'\n')
