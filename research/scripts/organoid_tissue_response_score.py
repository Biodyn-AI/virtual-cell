"""Score frozen tissue and individual-organoid predictions against the authors' reported assays."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from organoid_fitness_assay_score import correlation, directional_score
from organoid_tissue_response import FIGURE_GENES


def checked(folder,name,seal):
    file=folder/(name+'_forecast.npz')
    receipt=json.loads(seal.read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest()!=receipt['forecast_sha']:
        raise ValueError('Forecast digest mismatch: '+name)
    return np.load(file,allow_pickle=False)


def contrast_stats(y,p):
    p=np.where(abs(p)<1e-10,0.,p)
    return {'mae':float(np.mean(abs(y-p))),'correlation':correlation(y,p),'direction':directional_score(y,p)}


def tissue(folder,source,seal):
    with checked(folder,'tissue',seal) as b:
        genes=b['genes'][b['eligible']]
        bank=b['mean'][:,:,b['eligible']];names=b['methods'].tolist()
        samples=set(b['ids']); labels=b['tissues'];ids=b['ids']
        groups=b['groups'].tolist()
    screen=pd.read_csv(source/'screen_metadata.csv')
    s=screen[screen.PassesQC & screen.IsNextGen]
    means=pd.read_csv(source/'next_gen_dependency_lineage_tests.csv')
    means['gene']=means.Dependency.str.replace(r' \([0-9]+\)$','',regex=True)
    truth=[]
    for group in groups:
        known=set(s.loc[s.OncotreeLineage==group,'ModelID'])
        assert known==set(ids[labels==group]) and known<=samples
        subset=means[means.OncotreeLineage==group]
        if subset.gene.duplicated().any():raise ValueError('Duplicated target')
        if not subset['Ingroup n'].eq(len(known)).all():raise ValueError('Gene coverage differs from predicted cohort')
        truth.append(subset.set_index('gene')['Ingroup Mean'].reindex(genes).to_numpy())
    delta=truth[1]-truth[0];ok=np.isfinite(delta);delta=delta[ok]
    values=bank[:,1,ok]-bank[:,0,ok]
    stats={name:contrast_stats(delta,row) for name,row in zip(names,values)}
    chrom=pd.read_csv(source/'Homo_sapiens.gene_info.gz',sep='\t',usecols=['Symbol','chromosome'])
    assignment=chrom.drop_duplicates('Symbol',keep=False).set_index('Symbol').chromosome.reindex(genes[ok]).to_numpy()
    blocks=[np.where(assignment==str(k))[0] for k in list(range(1,23))+['X','Y']]
    blocks=[ix for ix in blocks if len(ix)]
    w=np.random.default_rng(7441).multinomial(len(blocks),[1./len(blocks)]*len(blocks),4000)
    error=np.stack([abs(values[:,ix]-delta[ix]).sum(1) for ix in blocks],axis=1)@w.T/(w@np.array([len(ix) for ix in blocks]))
    candidate=names.index('tissue_weighted_mean')
    gain=np.min(np.delete(error,candidate,axis=0),axis=0)-error[candidate]
    return dict(genes=int(ok.sum()),n_by_tissue={g:int(sum(labels==g)) for g in groups},methods=stats,
                chromosome_bootstrap_gain_vs_strongest=np.quantile(gain,[.025,.975]).tolist(),
                chromosome_covered_genes=sum(map(len,blocks)))


def gene_summary(y,p,t):
    abs_err=[];rs=[];pooled=[];within=[];counts=[];details=[]
    for j in range(y.shape[1]):
        ok=np.isfinite(y[:,j]) & np.isfinite(p[:,j])
        counts.append(int(ok.sum()))
        if ok.sum()<5:
            details.append(None)
            continue
        a=y[ok,j];b=p[ok,j]
        err=float(np.mean(abs(a-b)))
        rank=correlation(rankdata(a),rankdata(b))
        abs_err.append(err);rs.append(rank);details.append({'mae':err,'spearman':rank})
        pooled.append(np.stack((a-a.mean(),b-b.mean())))
        for group in np.unique(t[ok]):
            take=t[ok]==group
            if take.sum()>=2:
                within.append(np.stack((a[take]-a[take].mean(),b[take]-b[take].mean())))
    if not abs_err:return {'gene_counts':counts,'genes_evaluated':0}
    c=correlation(*np.concatenate(pooled,axis=1))
    w=correlation(*np.concatenate(within,axis=1)) if within else None
    return dict(genes_evaluated=len(abs_err),gene_counts=counts,macro_mae=float(np.mean(abs_err)),
                median_target_spearman=float(np.median(rs)),specificity=c,within_tissue_specificity=w,per_gene=details)


def example_truth(source,screen_ids,genes):
    table={}
    files={'ESR1':'ESR1_expr_addiction_example_table','HNRNPH1':'HNRNPH1_expr_addiction_example_table',
           'SCD':'SCD_KRAS_cn_alteration_example_table','KRAS':'onc_tsg_dependency_3_examples_table',
           'ENO1':'paralog_example_table'}
    for g,file in files.items():
        raw=pd.read_csv(source/(file+'.csv'),usecols=['ScreenID','Dependency','DependencyGeneEffect'])
        raw=raw[raw.Dependency.str.split().str[0].eq(g)]
        table[g]=raw.set_index('ScreenID').DependencyGeneEffect
    figure=pd.read_excel(source/'EDFig7-biomarker-associated dependency.xlsx',sheet_name='EDFig7be-example dependencies')
    for g in ('ERBB2','ELMO2','PROX1'):table[g]=figure.set_index('ScreenID')[g+'_Chronos']
    figure=pd.read_excel(source/'Fig3efgh-glial GBM-enriched dependency.xlsx',sheet_name='Fig3f-CDK6dep GBMclass1')
    table['CDK6']=figure.set_index('ScreenID').CDK6
    # Some source figures repeat unrelated CNS screens. Enforce uniqueness on the registered organoids.
    for g,col in table.items():
        table[g]=col.loc[col.index.isin(screen_ids)]
        if table[g].index.has_duplicates:raise ValueError('Ambiguous figure outcome for '+g)
    return np.column_stack([table[g].reindex(screen_ids).to_numpy(float) for g in genes])


def individuals(folder,source,shared,seal,marker_seal):
    with checked(folder,'tissue',seal) as b, checked(folder,'marker',marker_seal) as m:
        ids=b['ids'];tissue_labels=b['tissues'];genes=b['example_genes']
        if not np.array_equal(ids,m['ids']) or not np.array_equal(genes,m['genes']):raise ValueError('Marker axes differ')
        prior={k:v for k,v in zip(b['methods'],b['examples'])}
        marker={f'marker_{k}':v for k,v in zip(m['methods'],m['forecasts'])}
        eligible=np.isin(genes,b['genes'][b['eligible']])
    with np.load(shared/'bridge.npz') as bb:
        take=np.array([ids.tolist().index(s) for s in bb['br_ids']])
        groups=bb['br_group'];known=bb['br_known']
    meta=pd.read_csv(source/'screen_metadata.csv')
    reg=meta[meta.IsNextGen & meta.PassesQC & meta.ScreenType.eq('3DO')].set_index('ModelID')
    if reg.index.has_duplicates:raise ValueError('A screen is ambiguous')
    y=example_truth(source,reg.loc[ids[take],'ScreenID'].tolist(),genes)
    def average(z,unit,names):
        rows=[]
        for u in names:
            vals=z[unit==u];counts=np.isfinite(vals).sum(0)
            rows.append(np.divide(np.nansum(vals,axis=0),counts,out=np.full(vals.shape[1],np.nan),where=counts>0))
        return np.stack(rows)
    out={}
    for cohort,filter_ids,filter_genes in [('all',np.ones(len(take),bool),np.ones(len(genes),bool)),
                                           ('novel_genes',np.ones(len(take),bool),eligible),
                                           ('known_donors',known,np.ones(len(genes),bool))]:
        sets=groups[filter_ids];units=sorted(set(sets));selected=take[filter_ids]
        truth=average(y[filter_ids][:,filter_genes],sets,units)
        tissues=np.array([tissue_labels[selected][sets==u][0] for u in units])
        scores={};errors={}
        for name,val in {**prior,**marker}.items():
            pred=average(val[selected][:,filter_genes],sets,units)
            scores[name]=gene_summary(truth,pred,tissues)
            errors[name]=abs(truth-pred)
        enough=np.isfinite(truth).sum(0)>=5
        w=np.random.default_rng(519).multinomial(len(units),[1/len(units)]*len(units),4000)
        denom=w@np.isfinite(truth[:,enough])
        mae={}
        # Drop a bootstrap draw if it happens to contain no observed cases for any eligible gene.
        good=(denom>0).all(1)
        for k,e in errors.items():
            mae[k]=np.mean((w[good]@np.nan_to_num(e[:,enough]))/denom[good],axis=1)
        comparators=[a for a in mae if not a.startswith('marker_calibrated_') and a!='marker_marker_ensemble']
        gain=np.min([mae[k] for k in comparators],axis=0)-mae['marker_marker_ensemble']
        out[cohort]=dict(models=int(sum(filter_ids)),analysis_units=len(units),genes=genes[filter_genes].tolist(),
             responses=int(np.isfinite(truth[:,enough]).sum()),methods=scores,bootstrap_valid=int(sum(good)),
             source_only_ensemble_mae_gain_95=np.quantile(gain,[.025,.975]).tolist())
        for name in ['centered_patient_mix','november_transport']:
            rivals=[k for k in mae if not k.startswith('marker_calibrated_') and k!=name]
            gain=np.min([mae[k] for k in rivals],axis=0)-mae[name]
            out[cohort][name+'_mae_gain_95']=np.quantile(gain,[.025,.975]).tolist()
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['folder','source','shared','seal','marker_seal']:parser.add_argument(name,type=Path)
    a=parser.parse_args()
    output={'tissues':tissue(a.folder,a.source,a.seal),'individuals':individuals(a.folder,a.source,a.shared,a.seal,a.marker_seal)}
    (a.folder/'tissue_and_marker_scores.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
