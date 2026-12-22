"""Register gene identities and score frozen RNA curves against three archived MCF10A assays."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import score_broad_rna_transfer as broad
import score_exon_rna_transfer as exon
from score_dusp6_gse152409 import GENES_SHA

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
REG = RESULTS / 'flat90_external_registration.json.gz'
JOINT = RESULTS / 'flat90_external_freeze.json'
ARMS = {'mixed_cycle_parent','flat90_shrunk','flat90_full'}
SPECS = {
    'GSE254479': dict(minutes=[0,540,720,900],deprivation_hours=48,bolus_nM=3.12,reference='own_0h'),
    'GSE24391': dict(minutes=exon.CONFIG['GSE24391'][0],deprivation_hours=48,bolus_nM=3.12,reference='own_0h'),
    'GSE152409': dict(minutes=[0,1440,2880],deprivation_hours=18,bolus_nM=1.56,reference='matched_PBS'),
}
HGNC_SHA = '6df77ac3cbaeb86a6dce5e17d851ebb27b6b3cdcd2471a211a3d8464f00c54c4'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def archive(root, filename):
    paths = list(root.rglob(filename))
    require(len(paths)==1, f'Expected one archive member {filename}')
    return paths[0]


def verified(root, filename, identity):
    path = archive(root, filename)
    require(sha(path)==identity,'Archive identity changed: '+filename)
    return path


def read_json(path):
    opener = gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt') as stream:
        return json.load(stream)


def save(path, document):
    body = (json.dumps(document,allow_nan=False,separators=(',',':'))+'\n').encode()
    if path.suffix=='.gz':
        body = gzip.compress(body,mtime=0)
    if path.exists():
        require(path.read_bytes()==body,'Existing evidence differs: '+str(path))
    else:
        with path.open('xb') as stream:
            stream.write(body)


def historical_symbols(rows, genes):
    current = {row['symbol'] for row in rows}
    owners = defaultdict(set)
    for row in rows:
        for old in filter(None,row['prev_symbol'].split('|')):
            owners[old].add(row['symbol'])
    return {g:[g]+sorted(old for old,targets in owners.items() if targets=={g} and old not in current)
            for g in sorted(genes)}


def registration(raw):
    previous = RESULTS/'mixed_cycle_all_native_24h.json.gz'
    training = RESULTS/'native_rna_141_score.json.gz'
    gross_panel = RESULTS/'myc_protein_per_rna_reference_panel.json.gz'
    gross_samples = RESULTS/'myc_late_rna_evaluation.json'
    parent = read_json(previous)['groups']['remaining_untrained_genes']['joint_log2']
    native = read_json(training)['genes']
    names = sorted(g for g,v in parent.items() if abs(v)<1e-5)
    require(len(names)==90 and 'CDH1' in names, 'Native 90-gene roster changed')
    examined = set().union(*(set(c['genes']) for c in read_json(gross_panel)['cohorts'].values()))
    hgnc = verified(raw,'hgnc_complete_set.txt',HGNC_SHA)
    with hgnc.open() as stream:
        rows = [r for r in csv.DictReader(stream,delimiter='\t') if r['status']=='Approved']
    old = historical_symbols(rows,names)
    hgnc_rows = {r['symbol']:r for r in rows}
    probes_path = archive(raw,'GPL5188_family.soft.gz.bytes0-104857599')
    with gzip.open(probes_path,'rb') as stream:
        probes,table_hash,row_count = exon.core_probe_ids(stream,{x for nameset in old.values() for x in nameset})
    require(row_count==1432155 and table_hash==exon.TABLE_SHA, 'GPL5188 annotation identity')
    counts = verified(raw,broad.COUNT_SOURCE[0].split('/')[-1],broad.COUNT_SOURCE[2])
    # This pass extracts only the identifier field. Measures are first parsed in the score stage.
    with gzip.open(counts,'rb') as stream:
        next(stream)
        count_keys = [line.partition(b'\t')[0].decode() for line in stream]
    require(len(set(count_keys))==len(count_keys),'Nonunique count row identifiers')
    count_symbols = set(count_keys)
    refs = verified(raw,'wgEncodeGencodeAttrsV24.txt.gz',GENES_SHA)
    id_to_tx = defaultdict(set)
    id_to_names = defaultdict(set)
    stable_ids = {native[g]['id'] for g in names}
    with gzip.open(refs,'rt') as stream:
        for row in csv.reader(stream,delimiter='\t'):
            if row[0].split('.')[0] in stable_ids:
                id_to_tx[row[0]].add(row[4])
                id_to_names[row[0]].add(row[1])
    roster = {}
    for g in names:
        ens = native[g]['id']
        require(hgnc_rows[g]['ensembl_gene_id']==ens, 'Native/HGNC Ensembl mismatch '+g)
        ids = sorted(k for k in id_to_tx if k.split('.')[0]==ens)
        safe_id = next(iter(ids)) if len(ids)==1 and id_to_names[ids[0]].issubset(old[g]) else None
        matching = sorted(set(old[g]) & count_symbols)
        roster[g] = dict(id=ens,hgnc_id=hgnc_rows[g]['hgnc_id'],accepted_symbols=old[g],
            quarantine='Source cell-cycle FZR1 versus cadherin CDH1 RNA' if g=='CDH1' else None,
            train_log2=native[g]['observed_log2'], count_symbol=matching[0] if len(matching)==1 else None,
            count_candidates=matching,core_probes=sorted(p for sym in old[g] for p in probes[sym]),
            gencode_id=safe_id,transcripts=sorted(id_to_tx[safe_id]) if safe_id else [],
            gross_previously_examined=g in examined)
    prior = read_json(gross_samples)
    gross = {mode:[{k:s[k] for k in ('hour','PBS','EGF')} for s in groups] for mode,groups in prior['groups'].items()}
    libraries = {gsm:{k:s[k] for k in ('url','sha256','metadata_sha256')} for gsm,s in prior['samples'].items()}
    return dict(studies=SPECS,genes=roster,gross_groups=gross,gross_libraries=libraries,
        sources={p.name:sha(p) for p in [previous,training,gross_panel,gross_samples,hgnc,probes_path,refs,counts]},
        annotation_table_sha256=exon.TABLE_SHA, matrix_sha256=exon.CONFIG['GSE24391'][4],
        registered_forecast_arms=sorted(ARMS),primary_arm='flat90_shrunk',
        protocol_sha256=sha(ROOT/'docs/FLAT90_RNA_VALIDATION_PROTOCOL.md'))


def registered_forecast(document, series, spec, genes):
    require(document['series']==series and document['rna_minutes']==spec['minutes'] and
            document['deprivation_hours']==spec['deprivation_hours'] and document['bolus_nM']==spec['bolus_nM'],
            'Forecast series, dose, preparation or schedule differs')
    expected_reference = {'matched_PBS':'time-matched PBS','own_0h':'own T0'}[spec['reference']]
    require(document.get('reference')==expected_reference,'Forecast denominator differs')
    models = document['models']
    require(set(models)==ARMS, 'Forecast arms differ')
    times = spec['minutes']
    for name,panel in models.items():
        require(set(panel)==set(genes),'Incomplete forecast roster: '+name)
        for row in panel.values():
            fold = row['rna_fold']
            require(len(fold)==len(times) and fold[0]==1 and
                    all(math.isfinite(v) and v>0 for v in fold),'Invalid forecast curve')
    for amplitude,name in [(.5,'training_half_ramp'),(1.,'training_full_ramp')]:
        models[name] = {g:{'rna_fold':[2**(amplitude*r['train_log2']*min(t/1440,1)) for t in times]}
                        for g,r in genes.items()}
    return models


def freeze(reg):
    forecasts = {}
    # All series and arms must validate before any target data are opened.
    for series,spec in reg['studies'].items():
        path = RESULTS/f'flat90_{series.lower()}_forecast.json.gz'
        registered_forecast(read_json(path),series,spec,reg['genes'])
        forecasts[series] = sha(path)
    return dict(forecast_sha256=forecasts,registration_sha256=sha(REG),scorer_sha256=sha(Path(__file__)))


def folds_by_time(values, factors, sample_times):
    times = sorted(set(sample_times))
    means = [mean(v/f for v,f,minute in zip(values,factors,sample_times) if minute==t) for t in times]
    return [math.log2(v/means[0]) if min(v,means[0])>0 else None for v in means]


def score_subset(models, observed, genes, indices):
    scores, persistence = {}, {}
    for g in genes:
        values = observed[g]
        if not all(values[i] is not None for i in indices):
            continue
        curves = broad.panel_curves(models,g)
        scores[g] = {arm:mean(abs(math.log2(fold[i])-values[i]) for i in indices)
                     for arm,fold in curves.items()}
        scores[g]['no_change'] = mean(abs(values[i]) for i in indices)
        if all(values[i-1] is not None for i in indices):
            persistence[g] = mean(abs(values[i-1]-values[i]) for i in indices)
    if scores.keys()==persistence.keys():
        for g in scores:
            scores[g]['persistence']=persistence[g]
    summary = broad.aggregate(scores,genes)
    if not scores:
        return summary
    summary['wins_by_more_than_0.01'] = {m:sum(s['no_change']-s[m]>.01 for s in scores.values())
                                        for m in next(iter(scores.values()))}
    if scores.keys()!=persistence.keys():
        summary['persistence_eligible'] = broad.aggregate({g:dict(no_change=scores[g]['no_change'],
                    persistence=loss) for g,loss in persistence.items()},genes)
    return summary


def read_counts(raw, reg):
    records = sorted(read_json(verified(RESULTS,'gse254479_column_crosswalk_v1.json',broad.CROSSWALK_SHA))['links'],
                     key=lambda r:(r['EGF_elapsed_hours'],r['biological_replicate_label']))
    header = read_json(verified(RESULTS,'gse254479_header_metadata_v1.json',broad.HEADER_SHA))['header_fields']
    names = [r['processed_column_identifier'] for r in records]
    times = [r['EGF_elapsed_hours']*60 for r in records]
    labels = [r['biological_replicate_label'] for r in records]
    require(times==[t for t in SPECS['GSE254479']['minutes'] for _ in range(3)] and labels==[1,2,3]*4,
            'Unexpected sample times or labels')
    columns = [header.index(n) for n in names]
    path = verified(raw,broad.COUNT_SOURCE[0].split('/')[-1],broad.COUNT_SOURCE[2])
    rows = {}
    with gzip.open(path,'rt') as stream:
        reader = csv.reader(stream,delimiter='\t')
        require(next(reader)==header,'Unexpected count header')
        for row in reader:
            require(len(row)==len(header) and row[0] not in rows and
                    all(row[i].isascii() and row[i].isdecimal() for i in columns),'Invalid count row')
            rows[row[0]] = [int(row[i]) for i in columns]
    factors, n = broad.count_factors(rows.values())
    totals = [sum(column) for column in zip(*rows.values())]
    obs, details, variants = {}, {}, defaultdict(dict)
    for g,r in reg['genes'].items():
        counts = rows.get(r['count_symbol'])
        if r['quarantine'] or counts is None:
            obs[g] = [None]*4
            details[g] = {'exclusion':r['quarantine'] or 'No unique submitted gene symbol'}
        else:
            obs[g] = folds_by_time(counts,factors,times)
            details[g] = dict(raw_counts=counts,undefined_minutes=[t for t,v in zip(SPECS['GSE254479']['minutes'],obs[g]) if v is None])
            variants['total_library'][g] = folds_by_time(counts,totals,times)
            for label in sorted(set(labels)):
                keep = [i for i,b in enumerate(labels) if b!=label]
                variants[f'omit_label_{label}'][g] = folds_by_time([counts[i] for i in keep],
                                                    [factors[i] for i in keep],[times[i] for i in keep])
    return obs,details,variants,dict(samples=names,elapsed_minutes=times,labels=labels,size_factors=factors,
                                    normalization_gene_count=n,total_library_counts=totals)


def read_exon(raw, reg, cohort='GSE24391'):
    specimen,minutes,labels,_ = exon.sample_groups(cohort)
    times = exon.CONFIG[cohort][0]
    path = verified(raw,cohort+'_series_matrix.txt.gz',exon.CONFIG[cohort][4])
    signals = exon.matrix_signals(path.read_bytes(),cohort,
                        {p for row in reg['genes'].values() if not row['quarantine'] for p in row['core_probes']})
    obs, details, variants = {}, {}, defaultdict(dict)
    for gene,row in reg['genes'].items():
        if row['quarantine']:
            obs[gene] = [None]*len(times)
            details[gene] = {'exclusion':row['quarantine']}
            continue
        probes = row['core_probes']
        present = [p for p in probes if p in signals]
        per_probe = [folds_by_time(signals[p],[1.]*len(minutes),minutes) for p in present]
        # At each endpoint use probes with defined log ratios at that endpoint.
        def by_time(curves):
            groups = [[curve[i] for curve in curves if curve[i] is not None] for i in range(len(times))]
            return [median(group) if group else None for group in groups], [len(group) for group in groups]
        obs[gene], probe_n = by_time(per_probe)
        details[gene] = dict(annotated_probes=len(probes),array_present=len(present),positive_probes_by_time=probe_n)
        if not min(probe_n):
            details[gene]['exclusion'] = 'No unique mapped core/main probe or no positive group mean at one or more times'
        for label in sorted(set(labels)):
            keep = [i for i,r in enumerate(labels) if r==label]
            label_times = [minutes[i] for i in keep]
            measured_times = sorted(set(label_times))
            curves = []
            for p in present:
                log_folds = folds_by_time([signals[p][i] for i in keep],[1.]*len(keep),label_times)
                values = dict(zip(measured_times,log_folds))
                curves.append([values.get(t) for t in times])
            variants['label_'+label][gene] = by_time(curves)[0]
    return obs,details,variants,dict(samples=specimen,elapsed_minutes=minutes,labels=labels)


def read_gross(raw, reg):
    ids = {r['gencode_id']:g for g,r in reg['genes'].items() if r['gencode_id'] and not r['quarantine']}
    libs = {}
    for gsm,sample in reg['gross_libraries'].items():
        path = verified(raw,sample['url'].split('/')[-1],sample['sha256'])
        verified(raw,'GSM'+gsm+'_brief.soft',sample['metadata_sha256'])
        quant = defaultdict(dict)
        with gzip.open(path,'rt') as stream:
            reader = csv.reader(stream,delimiter='\t')
            require(next(reader)==['target_id','length','eff_length','est_counts','tpm'],'Gross transcript format')
            for row in reader:
                tags = row[0].split('|')
                if len(tags)<6 or tags[1] not in ids:
                    continue
                g = ids[tags[1]]
                require(tags[5] in reg['genes'][g]['accepted_symbols'] and tags[0] not in quant[g],
                        'Nonunique or mismatched transcript '+g)
                tpm = float(row[4])
                require(math.isfinite(tpm) and tpm>=0,'Invalid transcript TPM')
                quant[g][tags[0]] = tpm
        libs[gsm] = {g:math.fsum(v.values()) for g,v in quant.items()
                     if set(v)==set(reg['genes'][g]['transcripts'])}
    def contrast(gene, treated, controls):
        if not all(gene in libs[str(i)] for i in treated+controls):
            return None
        e,c = (mean(libs[str(i)][gene] for i in sample) for sample in (treated,controls))
        return math.log2(e/c) if min(e,c)>0 else None
    variants, details = defaultdict(dict), {}
    for g,r in reg['genes'].items():
        for mode,groups in reg['gross_groups'].items():
            folds = [0.]+[contrast(g,s['EGF'],s['PBS']) for s in groups]
            variants[mode][g] = folds if not r['quarantine'] else [None]*3
        for s in reg['gross_groups']['primary']:
            if s['hour']!=24:
                continue
            # Vary the 24h mean in one arm at a time. 48h primary has one library in each arm.
            for arm in ('EGF','PBS'):
                for omitted in s[arm]:
                    e = [i for i in s['EGF'] if i!=omitted]
                    c = [i for i in s['PBS'] if i!=omitted]
                    variants[f'24h_omit_{arm}_{omitted}'][g] = [0.,contrast(g,e,c),None]
        details[g] = dict(transcript_count=len(r['transcripts']),sample_tpm={gsm:entry.get(g) for gsm,entry in libs.items()})
        if r['quarantine'] or None in variants['primary'][g]:
            details[g]['exclusion'] = r['quarantine'] or 'Incomplete transcript identity or nonpositive EGF or PBS mean'
    obs = variants.pop('primary')
    return obs,details,variants,dict(groups=reg['gross_groups'])


def evaluation(raw, series, reg, seal):
    path = RESULTS/f'flat90_{series.lower()}_forecast.json.gz'
    require(sha(path)==seal['forecast_sha256'][series], 'Forecast changed after joint freeze')
    spec = reg['studies'][series]
    models = registered_forecast(read_json(path),series,spec,reg['genes'])
    reader = {'GSE254479':read_counts,'GSE24391':read_exon,'GSE152409':read_gross}[series]
    obs,details,variants,source = reader(raw,reg)
    indices = list(range(1,len(spec['minutes'])))
    resolved = [g for g,r in reg['genes'].items() if not r['quarantine']]
    fresh = [g for g in resolved if not reg['genes'][g]['gross_previously_examined']] if series=='GSE152409' else resolved
    summaries = {}
    for key,subset in [('resolved',resolved),('newly_examined',fresh)]:
        summaries[key] = dict(complete_curve=score_subset(models,obs,subset,indices),
            per_minute={t:score_subset(models,obs,subset,[i]) for i,t in enumerate(spec['minutes']) if i})
    sensitivity = {}
    for key,values in variants.items():
        eligible = [g for g in fresh if g in values]
        windows = [1] if series in ('GSE152409','GSE254479') else indices
        sensitivity[key] = score_subset(models,values,eligible,windows)
        if key in ('all_nominal','total_library'):
            sensitivity[key+'_complete_curve'] = score_subset(models,values,eligible,indices)
    for g,v in obs.items():
        details[g]['observed_log2'] = v
        # Preserve the primary arm's time-resolved errors as a convenient per-gene audit.
        pred = models['flat90_shrunk'][g]['rna_fold']
        details[g]['primary_gain_vs_constant_by_minute'] = [
            abs(y)-abs(math.log2(p)-y) if y is not None else None for y,p in zip(v,pred)]
    return dict(series=series,minutes=spec['minutes'],reference=spec['reference'],registered_n=90,
                identity_resolved_n=len(resolved),previously_unexamined_n=len(fresh),genes=details,
                summaries=summaries,sensitivity=sensitivity,source=source,seal=seal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['register','freeze','score'])
    parser.add_argument('raw',type=Path)
    parser.add_argument('--series', choices=list(SPECS))
    args = parser.parse_args()
    if args.operation=='register':
        save(REG,registration(args.raw))
    elif args.operation=='freeze':
        save(JOINT,freeze(read_json(REG)))
    else:
        require(args.series is not None,'Select a registered study')
        reg,seal = read_json(REG),read_json(JOINT)
        require(reg['protocol_sha256']==sha(ROOT/'docs/FLAT90_RNA_VALIDATION_PROTOCOL.md') and
                freeze(reg)==seal,'Joint predictions, registration or scorer have changed')
        report = evaluation(args.raw,args.series,reg,seal)
        save(RESULTS/f'flat90_{args.series.lower()}_score.json.gz',report)


if __name__=='__main__':
    main()
