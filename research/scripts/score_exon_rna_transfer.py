"""Score frozen twenty-gene trajectories using historical core exon probe measurements."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import urllib.request

from score_broad_rna_transfer import GENES, aggregate, error_scores, panel_curves
from score_gse6784_pulses import download, need, sha

CONFIG = {
    'GSE53405': ([0,20,40,60,120,240], 18, 1.56, 49658135,
                 'ed2c398776b737e118457ae20cead57655f00dd3ef7393c27eee4f80ee396a85'),
    'GSE24391': ([0,20,40,60,120,240,480], 48, 3.12, 139429326,
                 'f86eed91fa40f770b52fad86fb53a28f1d94bf6612d2fdb324690d59f58b90ee')
}
FAMILY='https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL5nnn/GPL5188/soft/GPL5188_family.soft.gz'
TABLE_SHA='fa67c34366a4a8d1e68589687b058836fd9e72068787ac1bd63cbe2d77add3a1'


def core_probe_ids(stream, genes):
    for line in stream:
        if line.strip()==b'!platform_table_begin': break
    cols=next(stream).decode().strip().split('\t')
    i,assignment,level,kind=[cols.index(k) for k in ('ID','gene_assignment','level','probeset_type')]
    mapping={g:[] for g in genes}
    digest=hashlib.sha256()
    count=0
    for line in stream:
        if line.strip()==b'!platform_table_end': break
        digest.update(line)
        count+=1
        row=line.rstrip(b'\r\n').split(b'\t')
        if row[level]!=b'core' or row[kind]!=b'main': continue
        pairs=[term.split(b' // ') for term in row[assignment].split(b' /// ')]
        if not pairs or any(len(pair)<2 for pair in pairs): continue
        symbols={pair[1].strip().decode() for pair in pairs}
        if len(symbols)==1 and next(iter(symbols)) in mapping:
            gene=symbols.pop()
            probe=row[i].decode()
            need(probe not in mapping[gene],'DUPLICATE_SELECTED_PROBE')
            mapping[gene].append(probe)
    return mapping,digest.hexdigest(),count


def read_core_annotation(genes=GENES):
    # Only the initial platform table of this large platform-and-samples family is needed.
    req=urllib.request.Request(FAMILY,headers={'Range':'bytes=0-104857599'})
    with urllib.request.urlopen(req,timeout=75) as response:
        need(response.status==206,'BYTE_RANGE_REQUIRED')
        with gzip.open(response,'rb') as stream:
            mapping,digest,rows=core_probe_ids(stream,genes)
    need(rows==1432155 and digest==TABLE_SHA and all(mapping.values()),'PLATFORM_IDENTITY')
    return mapping


def sample_groups(cohort):
    times=CONFIG[cohort][0]
    if cohort=='GSE24391':
        labels=[r for _ in times for r in 'ABC']
        minutes=[t for t in times for _ in 'ABC']
        samples=[f'GSM{i}' for i in range(601318,601339)]
        titles=[('untreated MCF10A cells ' if t==0 else f'{t}min EGF treated MCF10A cells ')+f'{t}{r}'
                for t,r in zip(minutes,labels)]
    else:
        minutes=[0,0,20,20,40,40,60,60,120,240]
        labels=['1','2']*4+['1','1']
        samples=[f'GSM{i}' for i in range(1290926,1290936)]
        titles=[('untreated MCF10A cells' if t==0 else f'{t}min EGF treated MCF10A cells')+f' rep {r}'
                for t,r in zip(minutes,labels)]
    return samples,minutes,labels,titles


def matrix_signals(body, cohort, probes):
    samples,minutes,labels,titles=sample_groups(cohort)
    selected={p.encode() for p in probes}
    signals,meta={},{}
    with gzip.open(io.BytesIO(body),'rb') as stream:
        for line in stream:
            if line.startswith(b'!series_matrix_table_begin'): break
            if line.startswith((b'!Sample_title\t',b'!Sample_geo_accession\t',b'!Sample_platform_id\t')):
                row=next(csv.reader([line.decode()],delimiter='\t'))
                meta[row[0]]=row[1:]
        indices=[meta['!Sample_geo_accession'].index(s) for s in samples]
        need([meta['!Sample_title'][j] for j in indices]==titles and
             set(meta['!Sample_platform_id'])=={'GPL5188'},'ARRAY_SAMPLE_IDENTITIES')
        need(next(csv.reader([next(stream).decode()],delimiter='\t'))==['ID_REF',*meta['!Sample_geo_accession']],
             'MATRIX_HEADER')
        for line in stream:
            if line.startswith(b'!series_matrix_table_end'): break
            first=line.partition(b'\t')[0].strip(b'"')
            if first not in selected: continue
            row=line.rstrip().split(b'\t')
            key=first.decode()
            need(key not in signals and len(row)==1+len(meta['!Sample_geo_accession']),'TARGET_ROW')
            vals=[float(row[j+1]) for j in indices]
            need(all(math.isfinite(v) for v in vals),'FINITE_SIGNAL')
            signals[key]=vals
    return signals


def probe_log_folds(values, sample_minutes, times):
    means=[statistics.mean(v for v,t in zip(values,sample_minutes) if t==time) for time in times]
    return [math.log2(v/means[0]) for v in means] if min(means)>0 else None


def validate(document, cohort):
    times,prep,dose,_,_=CONFIG[cohort]
    need(document.get('series')==cohort and document.get('rna_minutes')==times and
         document.get('deprivation_hours')==prep and document.get('bolus_nM')==dose,'MODEL_CONTEXT')
    models=document.get('models')
    need(isinstance(models,dict) and len(models)==6 and 'selected' in models and
         not {'no_change','persistence'} & models.keys(),'SIX_FROZEN_ARMS')
    for panel in models.values():
        need(isinstance(panel,dict) and panel.keys()==GENES.keys(),'ALL_TWENTY_GENES')
        for row in panel.values():
            fold=row.get('rna_fold') if isinstance(row,dict) else None
            need(isinstance(fold,list) and len(fold)==len(times) and fold[0]==1. and
                 all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in fold),'POSITIVE_FORECAST')
    return models


def evaluate(raw,digest,cohort):
    need(sha(raw)==digest,'FORECAST_CHECKSUM')
    models=validate(json.loads(raw),cohort)
    return evaluate_models(models,digest,cohort,read_core_annotation())


def evaluate_models(models,digest,cohort,mapping):
    times,_,_,size,identity=CONFIG[cohort]
    url=f'https://ftp.ncbi.nlm.nih.gov/geo/series/{cohort[:-3]}nnn/{cohort}/matrix/{cohort}_series_matrix.txt.gz'
    signals=matrix_signals(download(url,size,identity),cohort,{p for probes in mapping.values() for p in probes})
    samples,minutes,labels,_=sample_groups(cohort)
    # Separate label sensitivity uses only scheduled times represented in *every* label.
    shared=[t for t in times if {r for m,r in zip(minutes,labels) if m==t}==set(labels)]
    label_scores={r:{} for r in sorted(set(labels))}
    genes={}
    for gene,probes in mapping.items():
        curves=panel_curves(models,gene)
        folds={p:probe_log_folds(signals[p],minutes,times) for p in probes if p in signals}
        kept=[p for p,f in folds.items() if f is not None]
        report=dict(included=kept,absent=[p for p in probes if p not in signals],
                    nonpositive_group_mean=[p for p in folds if folds[p] is None])
        genes[gene]=report
        if not kept: continue
        observed=[statistics.median(folds[p][i] for p in kept) for i in range(len(times))]
        probe_scores=[error_scores(folds[p],curves) for p in kept]
        report.update(observed_log2=observed,mae=error_scores(observed,curves),
                      probes_better_than_constant={m:sum(p[m]<p['no_change'] for p in probe_scores) for m in models})
        for label in label_scores:
            indices=[j for j,(t,r) in enumerate(zip(minutes,labels)) if r==label and t in shared]
            single=[probe_log_folds([signals[p][j] for j in indices],shared,shared) for p in kept]
            eligible=[v for v in single if v is not None]
            if eligible:
                measured=list(map(statistics.median,zip(*eligible)))
                partial={arm:[v[times.index(t)] for t in shared] for arm,v in curves.items()}
                label_scores[label][gene]=error_scores(measured,partial)
    primary=aggregate({g:v['mae'] for g,v in genes.items() if 'mae' in v},mapping)
    return dict(series=cohort,forecast_sha256=digest,scorer_sha256=sha(Path(__file__).read_bytes()),
        annotation_table_sha256=TABLE_SHA,matrix_sha256=identity,samples=samples,sample_minutes=minutes,
        sample_labels=labels,genes=genes,primary=primary,replicate_minutes=shared,
        label_sensitivity={r:aggregate(scores,mapping) for r,scores in label_scores.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=CONFIG)
    parser.add_argument('--forecast',required=True,type=Path)
    parser.add_argument('--forecast-sha256',required=True)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    evidence=evaluate(args.forecast.read_bytes(),args.forecast_sha256,args.cohort)
    with args.output.open('xb') as f:
        f.write(gzip.compress(json.dumps(evidence,separators=(',',':'),allow_nan=False).encode()+b'\n',mtime=0))


if __name__=='__main__': main()
