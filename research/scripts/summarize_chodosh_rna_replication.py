"""Add the prospectively scored Chodosh four-hour dose series to the existing four-study gene ledger."""
from pathlib import Path
from statistics import mean

from score_flat90_transfer import RESULTS,read_json,require,save,sha


def update_evidence(prior,constant,modeled,tol):
    require(constant.keys()==modeled.keys() and constant.keys()<=prior.keys(),'Unknown or unmatched RNA targets')
    genes={};admitted=[];tested=0
    for g,studies in prior.items():
        positive=sorted(s for s,r in studies.items() if r['gain']>tol)
        if g in constant:
            if len(positive)>=2:
                admitted.append(g)
            if constant[g]-modeled[g]>tol:
                positive.append('Chodosh_HGF')
        measured=sorted([*studies,*(['Chodosh_HGF'] if g in constant else [])])
        genes[g]=dict(measured_studies=measured,studies_with_lower_mean_error=positive)
        tested+=int(bool(measured))
    return dict(genes=genes,tested_genes=tested,replicated={str(n):sorted(g for g,r in genes.items() if len(r['studies_with_lower_mean_error'])>=n)
                    for n in range(1,6)},held_chodosh=dict(admitted=sorted(admitted),n=len(constant),constant_mae=mean(constant.values()),
                    unrestricted_mae=mean(modeled.values()),gated_mae=mean(modeled[g] if g in admitted else c for g,c in constant.items())))


def review():
    earlier=RESULTS/'flat_rna_study_balanced_reliability.json.gz';new=RESULTS/'chodosh_hgf_rna_score.json.gz'
    prior=read_json(earlier);assay=read_json(new);scores=assay['primary']['panels']['all'];roster=RESULTS/'flat90_gupta_stock_freeze.json'
    expected=read_json(roster);require(set(prior['genes'])==set(expected['target_ids']) and len(prior['genes'])==89,'Different historical identities')
    modules={m:update_evidence(prior['genes'],scores['constant']['by_gene_mae'],scores[m]['by_gene_mae'],prior['threshold_abs_log2'])
             for m in ('fitted','nominal')}
    for report in modules.values():
        report['historical_miss_replication']={n:sorted(set(ids)&set(expected['repeat_misses'])) for n,ids in report['replicated'].items()}
    return dict(variants=modules,source_sha256={p.name:sha(p) for p in (earlier,new,roster,Path(__file__))},
                forecast_sha256=assay['forecast_sha256'],threshold_abs_log2=prior['threshold_abs_log2'],
                weighting='One vote per study when equally averaged eligible gene-level condition errors improve on constant')


if __name__=='__main__':
    save(RESULTS/'flat_rna_chodosh_five_study_reliability.json.gz',review())
