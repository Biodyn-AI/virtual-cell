"""Score public, selectively reported MSK prostate outcomes against frozen rankings."""
import argparse
import itertools
import json
from pathlib import Path
import re
import numpy as np
from scipy.stats import rankdata


def gene_auc(observed, strength):
    observed=np.asarray(observed,dtype=float)
    if not np.isfinite(observed).all():
        auc=np.full(observed.shape[1],np.nan)
        for mask in np.unique(np.isfinite(observed).T,axis=0):
            if not np.any(mask):
                continue
            columns=np.all(np.isfinite(observed)==mask[:,None],axis=0)
            auc[columns]=gene_auc(observed[np.ix_(mask,columns)],strength[np.ix_(mask,columns)])
        return auc
    n=observed.sum(0)
    pairs=n*(len(observed)-n)
    numerator=(rankdata(strength,axis=0)*observed).sum(0)-n*(n+1)/2
    return np.divide(numerator,pairs,out=np.full(len(n),np.nan),where=pairs>0)


def donor_specific_permutation(observed, strength):
    count=len(observed)
    if count<=7:
        order=np.array(list(itertools.permutations(range(count))))
        exact=True
    else:
        rng=np.random.default_rng(998659)
        order=np.array([rng.permutation(count) for _ in range(4000)])
        exact=False
    if not np.isfinite(observed).all():
        used=0
        null=np.zeros(len(order))
        observed_value=0.
        for col in range(observed.shape[1]):
            finite=np.isfinite(observed[:,col])
            y=observed[finite,col]
            if not (np.any(y==1) and np.any(y==0)):
                continue
            used+=1
            cases=np.flatnonzero(finite & (observed[:,col]==1))
            controls=np.flatnonzero(finite & (observed[:,col]==0))
            score=(strength[:,col,None]>strength[None,:,col]).astype(float)+.5*(strength[:,col,None]==strength[None,:,col])
            observed_value+=score[np.ix_(cases,controls)].mean()
            null+=score[order[:,cases,None],order[:,None,controls]].mean(axis=(1,2))
        if not used:return dict(permutations=len(order),p=None)
        more=int(np.sum(null>=observed_value-1e-10))
        return dict(permutations=len(order),p=more/len(order) if exact else (more+1)/(len(order)+1))
    n=observed.sum(0)
    keep=(n>0)&(n<count)
    if not keep.any():
        return dict(permutations=len(order),p=None)
    n=n[keep]
    ranks=rankdata(strength[:,keep],axis=0)
    denom=n*(count-n)
    left=observed[:,keep]/denom
    # For identical row order, the trace sums every positive's rank divided
    # by its gene's positive-negative pair count. The subtracted offset is
    # constant under donor permutation and may be omitted in a tail test.
    cross=left@ranks.T
    stat=np.trace(cross)
    null=cross[np.arange(count),order].sum(1)
    more=int(np.sum(null>=stat-1e-10))
    return dict(permutations=len(order),p=more/len(order) if exact else (more+1)/(len(order)+1))


def registered_donor(label):
    m=re.fullmatch(r'(?:MSK[\s_-]*)?PCA[\s_-]*(\d+)',str(label).upper())
    return f'MSK-PCa{int(m.group(1))}' if m else str(label)


def summarize(observed,strength,names):
    methods={}
    for name,p in zip(names,strength):
        auc=gene_auc(observed,p); per_donor=gene_auc(observed.T,p.T)
        methods[name]=dict(macro_gene_auc=float(np.nanmean(auc)),macro_donor_auc=float(np.nanmean(per_donor)),
                           evaluable_genes=int(np.isfinite(auc).sum()),evaluable_donors=int(np.isfinite(per_donor).sum()),
                           donor_permutation=donor_specific_permutation(observed,p))
    return dict(genes=observed.shape[1],donors=len(observed),positive=int(np.nansum(observed)),missing=int((~np.isfinite(observed)).sum()),methods=methods,
                rank_by_gene=sorted(names,key=lambda n:-methods[n]['macro_gene_auc']),
                rank_by_donor=sorted(names,key=lambda n:-methods[n]['macro_donor_auc']))


def main(root, input_csv, weke_file=None, weke_genes_key='genes', weke_effect_key='effect', weke_probability_key='probability',output_name='figure_scores.json'):
    import pandas as pd
    from organoid_msk_prostate import STUDY
    from organoid_trplet import digest
    from organoid_trplet_score import axis_map
    study=root/'analyses'/STUDY
    meta=pd.read_csv(study/'donor_metadata.csv').set_index('id')
    if digest(study/'project_forecasts.npz')!=json.loads((study/'project_seal.json').read_text())['forecast_sha256']:
        raise ValueError('Project forecast differs from the original')
    fig=pd.read_csv(input_csv,index_col=0)
    fig.index=[registered_donor(x) for x in fig.index]
    if not fig.index.is_unique or not fig.columns.is_unique or not (np.isin(fig,[0,1])|fig.isna().to_numpy()).all():
        raise ValueError('Figure calls must be a complete binary donor-by-gene matrix')
    with np.load(study/'project_forecasts.npz') as project:
        ids=[i for i in fig.index if i in project['ids']]
        axis=project['genes']; selection=np.isin(fig.columns,axis)
        genes=fig.columns[selection].to_numpy(dtype=str)
        methods=project['methods'].tolist()
        strength=-project['fitness'][:,axis_map(project['ids'],ids)][:,:,axis_map(axis,genes)]
        forecasts={n:v for n,v in zip(methods,strength)}
    rosters={'project':(genes,dict(forecasts))}
    external={}
    trplet=study/'trplet/canonical/new_organoid_predictions.npz'
    if trplet.exists():
        seal=json.loads((trplet.parent/'new_organoid_seal.json').read_text())
        if digest(trplet)!=seal['forecast_sha256']:raise ValueError('TrPLet numerical forecast changed')
        with np.load(trplet) as b:
            external['canonical_trplet']=(b['genes'],-b['p'][axis_map(b['ids'],ids)])
    if weke_file is not None:
        if digest(weke_file)!=json.loads((weke_file.parent/'native-seal.json').read_text())['forecasts_sha256']:
            raise ValueError('WEKE forecast changed since the source replay')
        with np.load(weke_file) as b:
            rows=axis_map(b['ids'],ids)
            external['weke_effect']=(b[weke_genes_key],-b[weke_effect_key][rows])
            external['weke_probability']=(b[weke_genes_key],b[weke_probability_key][rows])
    mixture=study/'weke/fixed_mixture.npz'
    if mixture.exists():
        if digest(mixture)!=json.loads((mixture.parent/'fixed_mixture_seal.json').read_text())['msk_sha256']:
            raise ValueError('Fixed mixture differs from its seal')
        with np.load(mixture) as b:
            rows=axis_map(b['ids'],ids)
            j=b['methods'].tolist().index('equal_deviation_mixture')
            external['equal_weke_mixture']=(b['genes'],-b['forecasts'][j,rows])
    common=genes.copy()
    for other_axis,value in external.values():
        common=common[np.isin(common,other_axis)]
        common=common[np.isfinite(value[:,axis_map(other_axis,common)]).all(0)]
    if external and len(common)>=2:
        f={k:v[:,axis_map(genes,common)] for k,v in forecasts.items()}
        for name,(other_axis,value) in external.items():
            f[name]=value[:,axis_map(other_axis,common)]
        rosters['all_external']=(common,f)
    for name,(other_axis,value) in external.items():
        common=genes[np.isin(genes,other_axis)]
        if len(common)<2:continue
        targets=axis_map(other_axis,common)
        mapped=value[:,targets]
        keep=np.isfinite(mapped).all(0)
        common=common[keep]
        f={k:v[:,axis_map(genes,common)] for k,v in forecasts.items()}
        f[name]=mapped[:,keep]
        rosters[name]=(common,f)
    out={}
    for cohort,keep in [('all',np.ones(len(ids),bool)),('no_identified_broad_model',~meta.loc[ids,'KnownBroadModel'].to_numpy())]:
        people=np.array(ids)[keep]
        if len(people)<2:continue
        for panel,(cols,bank) in rosters.items():
            events=fig.loc[people,cols].to_numpy(dtype=float)
            positives=np.nansum(events,axis=0)
            if not np.any((positives>0)&(positives<np.isfinite(events).sum(0))):
                continue
            record=summarize(events,np.stack([v[keep] for v in bank.values()]),list(bank))
            record.update(ids=people.tolist(),target_symbols=cols.tolist())
            out[cohort+'_'+panel]=record
    (study/output_name).write_text(json.dumps(dict(figure_sha256=digest(input_csv),cohorts=out),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path);parser.add_argument('binary_matrix',type=Path)
    parser.add_argument('--weke',type=Path);parser.add_argument('--weke-genes-key',default='genes')
    parser.add_argument('--weke-effect-key',default='effect');parser.add_argument('--weke-probability-key',default='probability')
    parser.add_argument('--output-name',choices=('figure_scores.json','signed_figure_scores.json'),default='figure_scores.json')
    a=parser.parse_args()
    main(a.root,a.binary_matrix,a.weke,a.weke_genes_key,a.weke_effect_key,a.weke_probability_key,a.output_name)
