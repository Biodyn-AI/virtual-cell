"""Evaluate a frozen 20-gene EGF-response panel in two independently released MCF10A cohorts."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import statistics

from score_dusp6_gse282654 import median_ratio_factors
from score_gse6784_downstream import median_probe_fold
from score_gse6784_pulses import (FAMILY, MATRIX, MINUTES, PLATFORM, SAMPLES,
                                  detection_calls, download, intensities, need, sha)

ROOT = Path(__file__).resolve().parents[1]
GENES = {'CCND1':'595', 'CCND2':'894', 'CCND3':'896', 'JUN':'3725', 'CDKN1A':'1026',
         'BBC3':'27113', 'PMAIP1':'5366', 'BCL2L11':'10018', 'EGFR':'1956', 'ERBB2':'2064',
         'ERBB3':'2065', 'MET':'4233', 'PDGFRA':'5156', 'PDGFRB':'5159', 'SPRY2':'10253',
         'DUSP1':'1843', 'FGFR1':'2260', 'FGFR2':'2263', 'IGF1R':'3480', 'INSR':'3643'}
SEEN = ('CCND1', 'CCND2', 'CCND3', 'JUN')
TIMES = {'GSE6784':MINUTES, 'GSE254479':[0,540,720,900]}
COUNT_SOURCE = ('https://ftp.ncbi.nlm.nih.gov/geo/series/GSE254nnn/GSE254479/suppl/'
                'GSE254479_MK_MCF10A_FASinhib_processed_data.txt.gz', 1317901,
                '1b7786231a2580809614f0e7d7fd67dc79224a1d01ea6eb03d276ccbd6b89288')
CROSSWALK_SHA = '31c8cd60cce5f02a99c8c4be24ada3a260268fe23db69979f169c9a9f50f0d22'
HEADER_SHA = 'f68cc3b9fce4fd8785fba4d10f48a58c90355ae84e817f9895f5b38049cc91b8'


def validate_forecast(document, cohort):
    times = TIMES[cohort]
    need(document.get('series')==cohort and document.get('rna_minutes')==times and
         document.get('deprivation_hours')=={'GSE6784':24,'GSE254479':48}[cohort] and
         document.get('bolus_nM')==3.12, 'FORECAST_CONTEXT')
    models = document.get('models')
    need(isinstance(models,dict) and len(models)>=2 and
         {'selected','myc_only'} & models.keys() and not {'no_change','persistence'} & models.keys(), 'MODEL_NAMES')
    for panel in models.values():
        need(isinstance(panel,dict) and panel.keys()==GENES.keys(), 'COMPLETE_PANEL')
        for row in panel.values():
            folds = row.get('rna_fold') if isinstance(row,dict) else None
            need(isinstance(folds,list) and len(folds)==len(times) and folds[0]==1 and
                 all(type(v) in (float,int) and math.isfinite(v) and v>0 for v in folds), 'POSITIVE_FOLD')
    return models


def map_probes(payload, entrez):
    """Retain ambiguous hits separately. Probe tier is chosen only from the release annotation."""
    probes = {g:{'unique':[], 'ambiguous':[]} for g in entrez}
    with gzip.open(io.BytesIO(payload),'rt') as stream:
        for line in stream:
            if line.strip()=='!platform_table_begin': break
        for row in csv.DictReader(stream,delimiter='\t'):
            if row['ID']=='!platform_table_end': break
            symbols = {s.strip() for s in row['Gene symbol'].split('///')}
            ids = {s.strip() for s in row['Gene ID'].split('///')}
            for gene,id_value in entrez.items():
                if gene in symbols or id_value in ids:
                    tier = 'unique' if symbols=={gene} and ids=={id_value} else 'ambiguous'
                    need(row['ID'] not in probes[gene][tier], 'PROBE_DUPLICATE')
                    probes[gene][tier].append(row['ID'])
    for row in probes.values():
        row['primary'] = ([p for p in row['unique'] if p.split('_',1)[1]=='at'] or
                          [p for p in row['unique'] if p.endswith('_s_at')])
    return probes


def error_scores(log_observed, panel, indices=None):
    indices = range(1,len(log_observed)) if indices is None else indices
    scores = {name:statistics.mean(abs(math.log2(curve[i])-log_observed[i]) for i in indices)
              for name,curve in panel.items()}
    scores['no_change'] = statistics.mean(abs(log_observed[i]) for i in indices)
    scores['persistence'] = statistics.mean(abs(log_observed[i-1]-log_observed[i]) for i in indices)
    return scores


def aggregate(scores, genes):
    used = [g for g in genes if g in scores]
    if not used: return {'genes':[]}
    methods = scores[used[0]].keys()
    mean = {m:statistics.mean(scores[g][m] for g in used) for m in methods}
    skill = {m:mean['no_change']-mae for m,mae in mean.items()}
    wins = {m:sum(scores[g][m]<scores[g]['no_change'] for g in used) for m in methods}
    leave_one = {}
    for m in methods:
        gains = [scores[g]['no_change']-scores[g][m] for g in used]
        if len(used)>1:
            variants = [statistics.mean(gains[:i]+gains[i+1:]) for i in range(len(gains))]
            leave_one[m] = [min(variants),max(variants)]
    return dict(genes=used, mae=mean, skill_vs_constant=skill, genes_better_than_constant=wins,
                drop_one_skill_range=leave_one)


def panel_curves(models, gene):
    return {name:panel[gene]['rna_fold'] for name,panel in models.items()}


def array_evaluation(models, registered_genes=GENES, seen_genes=SEEN):
    mapping = map_probes(download(*PLATFORM), registered_genes)
    selected = {p:p for row in mapping.values() for p in row['unique']}
    measured = intensities(download(*MATRIX), selected)
    calls = detection_calls(download(*FAMILY), measured, selected)
    genes, detection_sensitivity = {}, {}
    for gene,annotation in mapping.items():
        probes = annotation['primary']
        if not probes:
            genes[gene] = dict(annotation=annotation, exclusion='No uniquely assigned primary probe')
            continue
        curves = panel_curves(models,gene)
        observed = list(map(math.log2, median_probe_fold(measured,probes)))
        all_present = [p for p in probes if calls[p]==['P']*len(MINUTES)]
        if all_present:
            filtered = list(map(math.log2, median_probe_fold(measured,all_present)))
            detection_sensitivity[gene] = error_scores(filtered, curves)
        genes[gene] = dict(annotation=annotation, observed_log2=observed, mae=error_scores(observed,curves),
            all_present_primary=all_present,
            probes={p:{'signal':measured[p], 'detection':calls[p],
                       'mae':error_scores([math.log2(v/measured[p][0]) for v in measured[p]],curves)}
                    for p in annotation['unique']})
    scores = {g:e['mae'] for g,e in genes.items() if 'mae' in e}
    unseen = [g for g in registered_genes if g not in seen_genes]
    return dict(genes=genes, summaries={'new_genes':aggregate(scores,unseen), 'all_eligible':aggregate(scores,registered_genes),
        'seen_genes':aggregate(scores,seen_genes), 'new_all_present':aggregate(detection_sensitivity,unseen),
        'all_eligible_all_present':aggregate(detection_sensitivity,registered_genes)}, samples=SAMPLES[:7],
        source_sha256={'platform':PLATFORM[2], 'matrix':MATRIX[2], 'family':FAMILY[2]})


def count_factors(rows):
    """DESeq2 median-of-log-ratios over rows positive in all twelve registered libraries."""
    rows = list(rows)
    need(all(all(type(v) is int and v>=0 for v in row) for row in rows), 'COUNT_ROW')
    return median_ratio_factors(rows), sum(min(row)>0 for row in rows)


def grouped_log_fold(raw, factors, times, labels, omit=None):
    means = [statistics.mean(v/f for v,f,t,b in zip(raw,factors,times,labels) if t==minute and b!=omit)
             for minute in TIMES['GSE254479']]
    return [math.log2(x/means[0]) for x in means] if min(means)>0 else None


def count_evaluation(models, registered_genes=GENES):
    # Use primary SRA original-filename links, rather than numeric column order.
    cross = (ROOT/'results/gse254479_column_crosswalk_v1.json').read_bytes()
    header = (ROOT/'results/gse254479_header_metadata_v1.json').read_bytes()
    need(sha(cross)==CROSSWALK_SHA and sha(header)==HEADER_SHA, 'CROSSWALK_IDENTITY')
    records = sorted(json.loads(cross)['links'], key=lambda r:(r['EGF_elapsed_hours'], r['biological_replicate_label']))
    names = [r['processed_column_identifier'] for r in records]
    times = [r['EGF_elapsed_hours']*60 for r in records]
    labels = [r['biological_replicate_label'] for r in records]
    need(len(set(names))==12 and times==[t for t in TIMES['GSE254479'] for _ in range(3)] and labels==[1,2,3]*4,
         'MATCHED_SAMPLES')
    with gzip.open(io.BytesIO(download(*COUNT_SOURCE)), 'rt') as stream:
        reader = csv.reader(stream,delimiter='\t')
        columns = next(reader)
        need(columns==json.loads(header)['header_fields'], 'COUNT_HEADER')
        indices = [columns.index(n) for n in names]
        rows = {}
        for row in reader:
            need(len(row)==len(columns) and row[0] not in rows and
                 all(row[i].isascii() and row[i].isdecimal() for i in indices), 'UNIQUE_RAW_COUNTS')
            rows[row[0]] = [int(row[i]) for i in indices]
    factors, used = count_factors(rows.values())
    # Total-library normalization is a predeclared sensitivity on the same counts.
    totals = [sum(v) for v in zip(*rows.values())]
    genes, primary, early, library = {}, {}, {}, {}
    leave_one = {b:{} for b in (1,2,3)}
    for gene in registered_genes:
        counts = rows.get(gene)
        observed = grouped_log_fold(counts,factors,times,labels) if counts else None
        if observed is None:
            genes[gene] = dict(raw_counts=counts, exclusion='Missing row or a zero time-group mean')
            continue
        curves = panel_curves(models,gene)
        primary[gene] = error_scores(observed,curves)
        early[gene] = error_scores(observed,curves,[1])
        library[gene] = error_scores(grouped_log_fold(counts,totals,times,labels),curves)
        for b in leave_one:
            reduced = grouped_log_fold(counts,factors,times,labels,b)
            if reduced is not None: leave_one[b][gene] = error_scores(reduced,curves)
        genes[gene] = dict(raw_counts=counts, observed_log2=observed, mae=primary[gene])
    return dict(genes=genes, summaries={'all_eligible':aggregate(primary,registered_genes), 'egf_9h':aggregate(early,registered_genes),
        'total_library':aggregate(library,registered_genes),
        'omit_one_replicate_label':{b:aggregate(v,registered_genes) for b,v in leave_one.items()}},
        file_columns=names, times_minutes=times, biological_labels=labels, size_factors=factors,
        rows_used_for_factors=used, total_library_counts=totals, source_sha256={'counts':COUNT_SOURCE[2],
        'column_crosswalk':CROSSWALK_SHA,'header':HEADER_SHA})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=TIMES)
    parser.add_argument('--forecast',required=True,type=Path)
    parser.add_argument('--forecast-sha256',required=True)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    raw=args.forecast.read_bytes()
    need(sha(raw)==args.forecast_sha256,'FORECAST_CHECKSUM')
    models=validate_forecast(json.loads(raw),args.cohort)
    evidence=array_evaluation(models) if args.cohort=='GSE6784' else count_evaluation(models)
    evidence.update(series=args.cohort, forecast_sha256=sha(raw), scorer_sha256=sha(Path(__file__).read_bytes()),
                    methods=list(models), minutes=TIMES[args.cohort])
    body=json.dumps(evidence,allow_nan=False,separators=(',',':')).encode()+b'\n'
    with args.output.open('xb') as f: f.write(gzip.compress(body,mtime=0))


if __name__=='__main__':
    main()
