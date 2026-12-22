"""Retrospective, gene-level comparison of prespecified models on five external cohorts."""
import argparse
from collections import Counter
from math import log2
from pathlib import Path
from statistics import mean

from native_rna_coverage import RESULTS, read, write


def errors(observed,predicted):
    if any(v is None for v in observed):
        return None
    constant = mean(abs(v) for v in observed)
    model = mean(abs(v-p) for v,p in zip(observed,predicted,strict=True))
    return dict(model_MAE=model,constant_MAE=constant,improvement=constant-model)


def summarize():
    roster = read(RESULTS/'flat90_external_registration.json.gz')['genes']
    per_gene = {g:dict(stable_id=r['id'],quarantine=r['quarantine'],measurements={}) for g,r in roster.items()}
    studies = [('Koberlin_9h','gse254479',False),('Gross_24h_fresh','gse152409',False),
               ('Kiselev_early','gse69822',True),('Lauriola_early','gse53405',True)]
    for label,series,refined in studies:
        measured = read(RESULTS/f'flat90_{series}_score.json.gz')['genes']
        filename = 'refinement' if refined else 'forecast'
        model = 'flat90_transient' if refined else 'flat90_shrunk'
        forecasts = read(RESULTS/f'flat90_{series}_{filename}.json.gz')['models'][model]
        indices = slice(1,None) if refined else slice(1,2)
        for gene,registration in roster.items():
            if registration['quarantine'] or (series=='gse152409' and registration['gross_previously_examined']):
                continue
            observed = measured[gene]['observed_log2'][indices]
            value = errors(observed,[log2(x) for x in forecasts[gene]['rna_fold'][indices]])
            if value is not None:
                per_gene[gene]['measurements'][label]=value
    withdrawal = read(RESULTS/'gse26264_flat90_withdrawal_score.json.gz')
    for gene,r in withdrawal['genes'].items():
        value = errors([r['observed_log2']],[r['predicted_log2'][withdrawal['primary_arm']]])
        per_gene[gene]['measurements']['Baillo_withdrawal']=value
    names = [s[0] for s in studies]+['Baillo_withdrawal']
    cohorts = {}
    for name in names:
        eligible = [r['measurements'][name] for r in per_gene.values() if name in r['measurements']]
        cohorts[name]=dict(n=len(eligible),improved=sum(x['improvement']>0 for x in eligible),
                          mean_gain=mean(x['improvement'] for x in eligible))
    complete = {g:r['measurements'] for g,r in per_gene.items() if len(r['measurements'])==len(names)}
    counts = {}
    for threshold in (0,0.01):
        histogram = Counter(sum(r['improvement']>threshold for r in measurements.values()) for measurements in complete.values())
        counts[str(threshold)] = dict(histogram={i:histogram[i] for i in range(len(names)+1)},
            improved_in_every_cohort=sorted(g for g,v in complete.items() if min(x['improvement'] for x in v.values())>threshold))
    return dict(genes=per_gene,cohorts=cohorts,complete_five_cohort_n=len(complete),
                counts_by_model_gain_threshold=counts,
                scope='Previously unexamined Gross subset only. Early curves average per-gene error across all post-baseline times.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    write(parser.parse_args().output,summarize())
