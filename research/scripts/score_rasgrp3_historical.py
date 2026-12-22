"""Retrospective replay of the one-dose HGF RASGRP3 profile in four archived EGF assays."""
import argparse
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean

from replay_human_mature_rna_chase import subset_curves
from score_flat90_transfer import REG,RESULTS,archive,read_json,require,save,sha

TARGET='RASGRP3'
NUCLEAR='E-MTAB-5370'
ARRAYS=('GSE69822','GSE53405','GSE6784')
PROFILES={'native':'flat90-pol2','revised':'flat90-rasgrp3-hgf'}
IDENTITIES={'native':'84f4dbff7108e536a7533016a9db8369a673fc3b218a394f72f9fb915a1ed216',
            'revised':'bfef1bf93c7f33a6eabc143d45e3a688bfe40d48eb7ee5cfe0dc3e20f467d5e8'}


def forecast_path(arm):
    return RESULTS/f'rasgrp3_historical_{arm}.json.gz'


def simulate(arm):
    from forecast_flat_rna_promoters import PROTOCOLS
    from fit_erk_rna_response import background,forecast
    from score_pol2_rna_transfer import paired_forecast
    from vhcell.rna_regulation_profiles import build_research_profile
    model,_=build_research_profile(background(),PROFILES[arm],RESULTS)
    require(sha256(model.encode()).hexdigest()==IDENTITIES[arm],'Unexpected SBML')
    genes=sorted(read_json(RESULTS/'flat90_gupta_stock_freeze.json')['target_ids'])
    groups=[(18,1.56,False,ARRAYS[:2]),(24,3.12,False,ARRAYS[2:]),(48,3.12,True,[NUCLEAR])]
    curves={}
    if arm=='native':
        existing=read_json(RESULTS/'human_mature_rna_parent_replay.json.gz')
        require(existing['sbml_sha256']==IDENTITIES[arm],'Unexpected existing historical parent')
        curves={series:existing['studies'][series] for series in ARRAYS}
        groups=groups[-1:]
    for hours,dose,paired,studies in groups:
        clocks={s:([0,30] if s==NUCLEAR else PROTOCOLS[s][2]) for s in studies}
        shared=sorted({t for times in clocks.values() for t in times})
        label='+'.join(studies)
        run=forecast(model,genes,label,protocol=(hours,dose,shared),paired=paired)
        logfold=paired_forecast(run,label,hours,dose,shared,paired)
        for series,times in clocks.items():
            curves[series]=dict(log2=subset_curves(logfold,shared,times),shared_minutes=shared,precision=run['all_state_precision'])
    return dict(studies=curves,sbml_sha256=IDENTITIES[arm],gain_sha256=sha(RESULTS/'rasgrp3_one_dose_gain.json.gz'),
                historical_parent_sha256=sha(RESULTS/'human_mature_rna_parent_replay.json.gz'))


def score_panel(observed,parent,revised,indices):
    genes=sorted(g for g,curve in observed.items() if all(curve[i] is not None and isfinite(curve[i]) for i in indices))
    require(set(genes)<=parent.keys() and set(genes)<=revised.keys(),'Unexpected measured gene')
    errors={}
    for name,prediction in [('native',parent),('revised',revised),('constant',None)]:
        errors[name]={g:mean(abs((prediction[g][i] if prediction else 0.)-observed[g][i]) for i in indices) for g in genes}
    others=[g for g in genes if g!=TARGET]
    changes={g:max(abs(parent[g][i]-revised[g][i]) for i in indices) for g in others}
    def average(subset):
        return {label:mean(values[g] for g in subset) if subset else None for label,values in errors.items()}
    largest=max(changes,key=changes.get) if changes else None
    return dict(genes=genes,n=len(genes),panels=average(genes),others=average(others),other_n=len(others),
        wins_vs_constant={label:sum(e[g]<errors['constant'][g] for g in genes) for label,e in errors.items() if label!='constant'},
        max_other_forecast_change_log2=changes.get(largest),largest_other_gene=largest,
        other_genes_changed_over_0_01=[g for g in others if changes[g]>.01],
        rasgrp3=dict(observed=[observed[TARGET][i] for i in indices],native=[parent[TARGET][i] for i in indices],
                     revised=[revised[TARGET][i] for i in indices],mae=average([TARGET])) if TARGET in genes else None)


def measure(raw,nuclear):
    from score_flat90_amit import aggregate_probes,read_matrix
    from score_flat90_reserve import kiselev
    from score_flat90_transfer import read_exon
    from score_gse6784_pulses import detection_calls
    from score_nuclear_rna_challenge import SOURCE_SHA,count_matrix,observed_contrast
    reg=read_json(REG)
    sources={}
    variants={}
    def enroll(series,curves):
        path=RESULTS/f'flat90_{series.lower()}_score.json.gz'
        historical=read_json(path)
        genes=historical['summaries']['complete_curve']['genes']
        require(all(len(curves[g])==len(historical['minutes']) and
                    all(abs(a-b)<1e-12 for a,b in zip(curves[g],historical['genes'][g]['observed_log2']))
                    for g in genes),'Observed history changed in '+series)
        sources[series]=sha(path)
        return {g:curves[g] for g in genes}
    curves,metadata,sens,_=kiselev(raw,reg)
    variants[ARRAYS[0]]={'primary':enroll(ARRAYS[0],curves),'published_RPKM':sens['published_RPKM'],
        'ten_reads_in_each':{g:curve for g,curve in curves.items() if metadata[g].get('counts') and min(metadata[g]['counts'])>=10}}
    curves,_,sens,_=read_exon(raw,reg,ARRAYS[1])
    variants[ARRAYS[1]]={'primary':enroll(ARRAYS[1],curves),**sens}
    series=ARRAYS[2]
    source=read_json(RESULTS/'flat90_gse6784_score.json.gz')
    matrix=archive(raw,'GSE6784_series_matrix.txt.gz')
    family=archive(raw,'GSE6784_family.soft.gz')
    require(sha(matrix)==source['source']['matrix_sha256'] and sha(family)==source['source']['family_sha256'],
            'Amit matrix or detection-call identity changed')
    positives={p for r in source['genes'].values() for p in r['positive_probes']}
    signals=read_matrix(matrix,positives)
    calls=detection_calls(family.read_bytes(),signals,{p:p for p in positives})
    require(all(r['all_present_probes']==[p for p in r['positive_probes'] if calls[p]==['P']*len(source['minutes'])]
                for r in source['genes'].values()),'Amit native probe calls differ')
    variants[series]={}
    for label,field in [('primary','positive_probes'),('all_timepoints_present','all_present_probes')]:
        probes={g:r[field] for g,r in source['genes'].items() if r[field]}
        curves={g:aggregate_probes(ps,signals,len(source['minutes']))[0] for g,ps in probes.items()}
        variants[series][label]=enroll(series,curves) if label=='primary' else curves
    path=RESULTS/'flat90_nuclear_challenge_score.json.gz'
    source=read_json(path)
    require(all(sha(nuclear/n)==identity for n,identity in SOURCE_SHA.items()),'Nuclear source changed')
    counts=count_matrix(nuclear)
    factors=source['size_factors']
    primary={g:r['stable_id'] for g,r in source['genes'].items() if r['primary']}
    require(all(min(counts[k])>=10 and abs(observed_contrast(counts[k],factors)-source['genes'][g]['observed_log2'])<1e-12
                for g,k in primary.items()),'Nuclear group contrasts changed')
    totals=list(map(sum,zip(*counts.values())))
    variants[NUCLEAR]={'primary':{g:[0.,observed_contrast(counts[k],factors)] for g,k in primary.items()},
                       'total_library':{g:[0.,observed_contrast(counts[k],totals)] for g,k in primary.items()}}
    sources[NUCLEAR]=sha(path)
    for ctrl in range(0,6,2):
        for treated in range(1,6,2):
            variants[NUCLEAR][f'omit_columns_{ctrl}_{treated}']={g:[0.,observed_contrast(counts[k],factors,(ctrl,treated))] for g,k in primary.items()}
    return variants,sources


def grade(raw,nuclear):
    arms={arm:read_json(forecast_path(arm)) for arm in PROFILES}
    shapes={s:read_json(RESULTS/f'flat90_{s.lower()}_score.json.gz')['minutes'] for s in ARRAYS}
    shapes[NUCLEAR]=[0,30]
    assays,sources=measure(raw,nuclear)
    report={}
    for series,variants in assays.items():
        projections=[arms[arm]['studies'][series]['log2'] for arm in PROFILES]
        full=range(1,len(shapes[series]))
        scored={}
        for label,curves in variants.items():
            # Both Lauriola array labels include 20, 40 and 60 minutes. One label
            # lacks later specimens. Use their measured common window for each.
            slots=[1,2,3] if label.startswith('label_') else full
            scored[label]=score_panel(curves,*projections,slots)
        report[series]=dict(minutes=shapes[series],variants=scored)
    return dict(studies=report,source_sha256=sources,forecasts_sha256={a:sha(forecast_path(a)) for a in PROFILES})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=[*PROFILES,'score'])
    cli.add_argument('--raw',type=Path)
    cli.add_argument('--nuclear',type=Path)
    args=cli.parse_args()
    if args.action=='score':
        require(args.raw and args.nuclear,'Requires original historical and nuclear source directories')
        save(RESULTS/'rasgrp3_historical_transfer.json.gz',grade(args.raw,args.nuclear))
    else:
        save(forecast_path(args.action),simulate(args.action))
