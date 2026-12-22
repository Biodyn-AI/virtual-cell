"""Audit replicate-level RNA response bounds and distinguish occupancy from abundance."""
from math import isfinite,log2
from statistics import mean

from score_flat90_transfer import RESULTS,read_json,require,save,sha

GENES=('RHEB','RPS6KA2')


def robust_interval(folds):
    """Strict common improvement over zero in absolute log error, for every supplied observation."""
    if not folds or any(x is None for x in folds):
        return None
    require(all(isfinite(x) for x in folds),'Nonfinite measured log fold')
    if min(folds)>0:
        return [0.,2*min(folds)]
    if max(folds)<0:
        return [2*max(folds),0.]
    return None


def audit():
    names={'Carrera':'flat90_gupta_stock_score','medium':'ccne2_medium_release_external_score',
        'Benary':'benary_single_cell_external_score','Chodosh':'chodosh_hgf_rna_score',
        'Koeberlin':'flat90_gse254479_score','Gross_HGF':'hgf_broad_rna_external_score',
        'EV_medium':'e2f1_induction_conditional_score','pol2':'flat90_pol2_score','chase':'human_mature_rna_chase_fit'}
    paths={k:RESULTS/(v+'.json.gz') for k,v in names.items()}
    studies={k:read_json(v) for k,v in paths.items()}
    output={}
    def record(contrast,folds,eligible,units):
        return dict(effect=contrast,replicate_or_cross_arm_folds=folds,original_eligible=eligible,
                    all_observed_pairs_strict_improvement_log2=robust_interval(folds),sampling_units=units)
    for gene in GENES:
        g={}
        c=studies['Carrera']['genes'][gene]
        for i,h in enumerate((30,90,180),1):
            v=c['observed']
            g[f'Carrera_{h}min']=record(v['guide_balanced'][i],[v[k][i] for k in ('NT1_rep1','NT1_rep2','NT2')],c['eligible'],'three culture labels')
        for h,r in studies['medium']['observed']['median_ratio'][gene]['release'].items():
            g[f'medium60_{h}h']=record(r['pooled'],list(r['replicates'].values()),r['eligible'],'own-zero biological labels')
        for arm,m in studies['Benary']['observations'].items():
            for h,r in zip((15,20,30) if arm=='EGF' else (20,30),m['median_ratio'][gene]):
                g[f'Benary_{arm}_{h}h']=record(r['mean'],r['replicates'],r['eligible'],'two biological collections')
        donor=studies['Chodosh']
        samples=donor['primary']['samples'];physical=donor['physical_log2_expression'][gene]
        for dose,r in donor['primary']['observed'].items():
            folds=[physical[a]-physical[b] for a in samples[dose] for b in samples['0']]
            g[f'Chodosh_{dose}']=record(r[gene],folds,True,'four treated by four control cultures; comparisons share cultures')
        k=studies['Koeberlin'];v=k['genes'][gene]['raw_counts'];f=k['source']['size_factors']
        for group,h in enumerate((9,12,15),1):
            g[f'Koeberlin_{h}h']=record(k['genes'][gene]['observed_log2'][group],
                [log2((v[group*3+i]/f[group*3+i])/(v[i]/f[i])) for i in range(3)],min(v)>=10,'three biological labels')
        for h,window in studies['Gross_HGF']['windows']['clean'].items():
            r=window['measurements'][gene]
            g[f'Gross_HGF_{h}h']=record(r['log2'],r['pairwise_log2'],r['eligible'],'all treated-to-PBS pairs; controls shared')
        ev=studies['EV_medium']['observed_log2']['medium_vs_zero'][gene]
        g['medium36_12h']=record(mean(ev),ev,True,'two empty-vector biological replicates')
        pol=studies['pol2'];f=pol['library_tags']
        for region,values in pol['region_counts'][gene].items():
            normalized=[n/size for n,size in zip(values,f)]
            for t,j in [(20,2),(60,4)]:
                pairs=[log2(normalized[a]/normalized[b]) if min(normalized[a],normalized[b])>0 else None
                       for a in (j,j+1) for b in (0,1)]
                g[f'pol2_{region}_{t}min']=record(pol['observed_log2'][region][gene][j//2],pairs,
                    min(values)>=10,'two treated by two untreated libraries; polymerase occupancy')
        chase=studies['chase']['genes'][gene]
        output[gene]=dict(observations=g,decay_evidence=dict(registered_eligible=chase['eligible'],
            reason=chase['reason'],native_half_minutes=chase['native_half_min'],corrected_observed_fraction=chase['observed_fraction']))
    return dict(genes=output,source_sha256={k:sha(p) for k,p in paths.items()})


if __name__=='__main__':
    save(RESULTS/'rheb_rsk3_replicate_bounds.json.gz',audit())
