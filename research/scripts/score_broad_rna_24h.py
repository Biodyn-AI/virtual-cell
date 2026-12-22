"""Score registered full-cell, time-matched EGF/PBS predictions against GSE282654."""
import argparse
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

from score_dusp6_gse282654 import (COUNTS_URL, HEADER, MAX_COMPRESSED, SELECTED_COLUMNS,
                                   score_csv, unpack_counts)

ROOT=Path(__file__).resolve().parents[1]


def compare_panel(normalized, forecasts):
    if (not forecasts or 'no_change' in forecasts or
            any(set(folds)!=set(normalized) for folds in forecasts.values())):
        raise ValueError('All model arms must predict the identical RNA panel')
    included={}
    omitted=[]
    for gene,values in normalized.items():
        if len(values)!=6 or any(v<0 or not math.isfinite(v) for v in values):
            raise ValueError('Six valid normalized RNA measurements required')
        groups=values[:3],values[3:]
        if min(mean(g) for g in groups)==0:
            omitted.append(gene)
            continue
        obs=math.log2(mean(groups[1])/mean(groups[0]))
        modeled={name:math.log2(folds[gene]) for name,folds in forecasts.items()}
        if not all(math.isfinite(v) for v in modeled.values()):
            raise ValueError('Finite model folds required')
        modeled['no_change']=0.
        included[gene]=dict(normalized_samples=values,observed_log2=obs,predicted_log2=modeled,
                            absolute_error_log2={n:abs(p-obs) for n,p in modeled.items()})
    names=[*forecasts,'no_change']
    if not included:
        raise ValueError('No scoreable RNA')
    overall={n:mean(r['absolute_error_log2'][n] for r in included.values()) for n in names}
    sensitivity={n:[] for n in forecasts}
    for a in range(3):
        for b in range(3):
            skills={n:[] for n in forecasts}
            for row in included.values():
                values=row['normalized_samples']
                control=mean(v for i,v in enumerate(values[:3]) if i!=a)
                treated=mean(v for i,v in enumerate(values[3:]) if i!=b)
                if min(control,treated)<=0:
                    break
                obs=math.log2(treated/control)
                for n in forecasts:
                    skills[n].append(abs(obs)-abs(row['predicted_log2'][n]-obs))
            for n in forecasts:
                sensitivity[n].append(mean(skills[n]) if len(skills[n])==len(included) else None)
    return dict(genes=included,excluded=omitted,macro_mae_log2=overall,leave_one_per_group_skill=sensitivity)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('forecast',type=Path)
    p.add_argument('digest')
    p.add_argument('output',type=Path)
    args=p.parse_args()
    locked=args.forecast.read_bytes()
    if sha256(locked).hexdigest()!=args.digest:
        raise ValueError('Forecast identity mismatch')
    preds=json.loads(locked)
    if (preds['series'],preds['rna_minutes'],preds['deprivation_hours'],preds['bolus_nM'])!=('GSE282654',[0,1440],18,1.56):
        raise ValueError('Unexpected 24h matched assay')
    prior=json.loads((ROOT/'results/gse282654_dusp6_score.json').read_bytes())
    old=json.loads((ROOT/'results/gse69822_regulated_rna_score.json').read_bytes())['genes']
    ids={name:r['id'] for name,r in old.items() if name not in ('DUSP6','FOS','MYC','ERBB4')}
    if any(set(arm)!=set(ids) for arm in preds['models'].values()):
        raise ValueError('Model panel identity mismatch')
    forecasts={}
    for n,arm in preds['models'].items():
        folds={k:v['rna_fold'] for k,v in arm.items()}
        if any(len(s)!=2 or s[0]!=1 or not math.isfinite(s[1]) or s[1]<=0 for s in folds.values()):
            raise ValueError('Invalid sealed fold')
        forecasts[n]={k:s[1] for k,s in folds.items()}
    with urlopen(COUNTS_URL,timeout=60) as f:
        blob=f.read(MAX_COMPRESSED+1)
    expanded=unpack_counts(blob)
    if sha256(blob).hexdigest()!=prior['input_compressed_sha256'] or sha256(expanded).hexdigest()!=prior['input_uncompressed_sha256']:
        raise ValueError('Counts release changed')
    replay=score_csv(expanded,0.)
    if replay['size_factors']!=prior['size_factors'] or replay['normalized_DUSP6_samples']!=prior['normalized_DUSP6_samples']:
        raise ValueError('Six-sample size factors or control gene replay differed')
    normalized={}
    ix=[HEADER.index(c) for c in SELECTED_COLUMNS]
    factors=[replay['size_factors'][c] for c in SELECTED_COLUMNS]
    reader=csv.reader(io.StringIO(expanded.decode()))
    if next(reader)!=HEADER:
        raise ValueError('Changed header')
    for row in reader:
        gene_id=row[0].split('.')[0]
        gene=row[1]
        if gene in ids or gene_id in ids.values():
            if ids.get(gene)!=gene_id or gene in normalized:
                raise ValueError('Ambiguous gene or identifier')
            normalized[gene]=[float(row[i])/s for i,s in zip(ix,factors)]
    report=compare_panel(normalized,forecasts)
    report.update(series='GSE282654',forecast_sha256=args.digest,sample_order=SELECTED_COLUMNS,
                  counts_sha256=prior['input_compressed_sha256'],normalization_genes=replay['normalization_genes'])
    with args.output.open('x') as f:
        json.dump(report,f,separators=(',',':'),allow_nan=False);f.write('\n')
    print(report['macro_mae_log2'])


if __name__=='__main__':
    main()
