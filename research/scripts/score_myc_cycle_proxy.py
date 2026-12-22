"""Measure how well a common cell-cycle marker predicts MYC across culture protocols."""
import argparse
from collections import defaultdict
import json
from math import log2
from pathlib import Path
from statistics import mean

from compare_myc_study_platforms import ROOT, GROSS_CONDITIONS, TMT_CONDITIONS, rows
from score_flat90_transfer import verified


def fit_marker(samples):
    grouped = defaultdict(list)
    for study,x,y in samples:
        grouped[study].append((x,y))
    cx = {s:mean(x for x,_ in xy) for s,xy in grouped.items()}
    cy = {s:mean(y for _,y in xy) for s,xy in grouped.items()}
    # Each study contributes equally despite having different numbers of training arms.
    variance = sum(mean((x-cx[s])**2 for x,_ in xy) for s,xy in grouped.items())
    if variance<=1e-16:
        raise ValueError('A within-study slope cannot be identified')
    covariance = sum(mean((x-cx[s])*(y-cy[s]) for x,y in xy) for s,xy in grouped.items())
    slope = covariance/variance
    return dict(slope=slope,intercepts={s:cy[s]-slope*cx[s] for s in grouped},marker_free_means=cy,
                design_rank=len(grouped)+1,calibration_arms=len(samples))


def score(source):
    panel = json.loads((ROOT/'results/myc_cross_study_platforms.json').read_bytes())
    keys = ['MYC','CCNB1','PCNA']
    annotated = {g:panel['shared_antibodies'][g]['antibody'] for g in keys}
    release = panel['source_sha256']
    def acquired(name):
        return rows(verified(source,name,release[name]))
    arrays = {r['antibody']:r for r in acquired('MDD_RPPA_Level4.csv') if r['antibody'] in annotated.values()}
    gross = {g:arrays[a] for g,a in annotated.items()}
    mclean = {r['Index']:r for r in acquired('abundance_gene_None.tsv') if r['Index'] in keys}
    ligand_keys = {'Gross':{k:v for k,v in GROSS_CONDITIONS.items() if k!='PBS'},
                   'McLean':{k:v for k,v in TMT_CONDITIONS.items() if k!='PBS'}}
    def ratio(study,gene,ligand,hour):
        slug = ligand_keys[study][ligand]
        if study=='Gross':
            return float(gross[gene][f'{slug}_{hour}'])-float(gross[gene][f'PBS_{hour}'])
        return log2(float(mclean[gene][f'{slug}_{hour}hr'])/float(mclean[gene][f'pbs_{hour}hr']))
    report = {}
    for marker in ('CCNB1','PCNA'):
        training = [(s,ratio(s,marker,g,24),ratio(s,'MYC',g,24)) for s,arms in ligand_keys.items()
                    for g in arms if 'EGF' not in g.split('_')]
        fit = fit_marker(training)
        values = {}
        scores = {}
        for study,arms in ligand_keys.items():
            for hour in ([4,8,24,48] if study=='Gross' else [24]):
                records = {}
                for ligand in arms:
                    mc = ratio(study,marker,ligand,hour)
                    target = ratio(study,'MYC',ligand,hour)
                    model = fit['intercepts'][study]+fit['slope']*mc
                    pred = dict(marker=model,study_mean=fit['marker_free_means'][study],constant=0.)
                    records[ligand] = dict(marker_fold=2**mc,observed=2**target,predicted={m:2**v for m,v in pred.items()},
                        absolute_errors={m:abs(v-target) for m,v in pred.items()})
                key = f'{study}_{hour}h'
                values[key] = records
                if hour!=24:
                    scores[key] = {m:mean(r['absolute_errors'][m] for r in records.values())
                                   for m in ('marker','study_mean','constant')}
        report[marker] = dict(fit=fit,training_conditions={s:[g for g in arms if 'EGF' not in g.split('_')]
                              for s,arms in ligand_keys.items()},arms=values,held_out_times_MAE_log2=scores)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_root',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with args.output.open('x') as stream:
        json.dump(score(args.source_root),stream,indent=2,allow_nan=False)
        stream.write('\n')
