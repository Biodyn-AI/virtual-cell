"""Retrospective 24-gene challenge with a sealed forecast and previously used RNA cohort."""
import argparse
import csv
import gzip
import io
import json
import math
from pathlib import Path
import statistics

from score_dusp6_gse69822 import COLUMNS, COUNT_HEADER_SHA, MINUTES, RPKM_HEADER_SHA, fetch, need, sha

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = 'results/signal_dependent_expression_candidates_v2.json'
OLD = 'results/gse69822_dusp6_score.json'
SPECIES = 'data/sparced/input_files/Species.txt'
PINS = {INVENTORY:'dcee2f626306216193f484ae99648632c358cc84b7386d84ae5f46d041695f94',
        OLD:'489f680d733ea9610565a01f6a4a97f1c7b69c4db96444ca5cece800e6a67c44',
        SPECIES:'7761c0ba305960908dbf7ff768c95750d177b8de49e915f1ef644af73b9914e8'}
METHODS = ('native','revised','no_change','persistence')


def locked_inputs():
    contents = {name:(ROOT/name).read_bytes() for name in PINS}
    need(all(sha(contents[k])==v for k,v in PINS.items()), 'PANEL_INPUT_SHA')
    inventory = json.loads(contents[INVENTORY])
    compartments = {r['gene']:r['RNA_compartment'] for r in inventory['inventory']}
    need(len(compartments)==inventory['regulated_gene_count']==24, 'PANEL_24')
    gene_ids = {}
    for row in csv.DictReader(io.StringIO(contents[SPECIES].decode()),delimiter='\t'):
        symbol = row['Annotation_HGNC']
        if symbol in compartments and row['species']=='m_'+symbol:
            # The source text annotates the three cyclin-D RNAs as cytoplasmic.
            # The executable SBML and frozen model inventory both place them in Nucleus.
            expected_text = 'Cytoplasm' if symbol in ('CCND1','CCND2','CCND3') else compartments[symbol]
            need(symbol not in gene_ids and row['compartment']==expected_text, 'MODEL_RNA_ID')
            gene_ids[symbol] = row['Annotation_ENSEMBL']
    need(gene_ids.keys()==compartments.keys() and len(set(gene_ids.values()))==24, 'UNIQUE_MODEL_GENES')
    return compartments,gene_ids,json.loads(contents[OLD])


def archive(info):
    compressed = fetch(info['url'],info['compressed_bytes'])
    need(sha(compressed)==info['compressed_sha256'], 'RELEASE_SHA')
    return gzip.decompress(compressed)


def verify_annotation(payload, ids):
    stream = io.BytesIO(payload)
    need(sha(stream.readline())==RPKM_HEADER_SHA, 'ANNOTATION_HEADER')
    reverse = {v:k for k,v in ids.items()}
    seen = set()
    for row in stream:
        # Discard the remaining fields unparsed, including every RPKM and SD.
        key,symbol,*_ = row.split(None,2)
        key,symbol = key.decode(),symbol.decode()
        if key in reverse or symbol in ids:
            need(reverse.get(key)==symbol and ids.get(symbol)==key, 'AMBIGUOUS_AUTHOR_MAPPING')
            seen.add(symbol)
    need(seen==ids.keys(), 'ANNOTATION_COVERAGE')


def panel_forecasts(contract, compartments):
    rows = contract.get('genes')
    need(contract.get('minutes')==MINUTES and type(rows) is list, 'FORECAST_TIMES')
    need(len(rows)==len(compartments) and {r.get('gene') for r in rows}==compartments.keys(), 'FORECAST_GENE_SET')
    forecasts = {}
    for row in rows:
        symbol = row['gene']
        need(row['compartment']==compartments[symbol], 'FORECAST_COMPARTMENT')
        forecasts[symbol] = {}
        for model in ('native','revised'):
            values = row[model+'_fold']
            if values is not None:
                need(type(values) is list and len(values)==len(MINUTES) and
                     all(type(v) in (int,float) and math.isfinite(v) and v>0 for v in values)
                     and values[0]==1, 'FORECAST_FOLD')
            forecasts[symbol][model] = values
    return forecasts


def read_targets(payload, ids, header_sha=COUNT_HEADER_SHA):
    need(sha(payload.split(b'\n',1)[0]+b'\n')==header_sha, 'COUNT_HEADER')
    reader = csv.reader(io.TextIOWrapper(io.BytesIO(payload),encoding='utf-8',newline=''),strict=True)
    header = next(reader)
    need(header[0]=='Gene_ID' and [c for c in header if c.startswith('wt_')]==COLUMNS, 'COHORT_COLUMNS')
    selected = [header.index(c) for c in COLUMNS]
    reverse = {v:k for k,v in ids.items()}
    rows = {}
    for row in reader:
        symbol = reverse.get(row[0].split('.',1)[0])
        if symbol is None:
            continue
        need(len(row)==len(header) and symbol not in rows, 'DUPLICATE_OR_BAD_TARGET')
        values = [row[i] for i in selected]
        need(all(v.isascii() and v.isdecimal() for v in values), 'UNSIGNED_COUNT')
        rows[symbol] = list(map(int,values))
    return rows


def observation(counts,factors):
    normalized = [n/f for n,f in zip(counts,factors,strict=True)]
    means = [statistics.mean(normalized[i:i+3]) for i in range(0,18,3)]
    zeros = [MINUTES[i] for i,v in enumerate(means) if v==0]
    return {'mean_normalized_count':means, 'zero_mean_minutes':zeros,
            'fold':None if zeros else [v/means[0] for v in means]}


def direction(log2_fold, threshold):
    return int(log2_fold>threshold) - int(log2_fold< -threshold)


def gene_metrics(observed, projected):
    values = {**projected,'no_change':[1]*6,'persistence':[1,*observed[:-1]]}
    y = list(map(math.log2,observed[1:]))
    scores = {}
    for model,terms in values.items():
        p = list(map(math.log2,terms[1:]))
        scores[model] = {'mae_log2':statistics.mean(abs(a-b) for a,b in zip(y,p,strict=True)),
                         'direction_correct_exact':sum(direction(a,0)==direction(b,0) for a,b in zip(y,p,strict=True)),
                         'direction_correct_0p1':sum(direction(a,.1)==direction(b,.1) for a,b in zip(y,p,strict=True))}
    return scores


def aggregate(metrics):
    size = len(metrics)
    methods = {}
    for model in METHODS:
        rows = [s[model] for s in metrics.values()]
        methods[model] = {'macro_mae_log2':statistics.mean(r['mae_log2'] for r in rows) if rows else None,
                          'correct_directions_exact':sum(r['direction_correct_exact'] for r in rows),
                          'correct_directions_0p1':sum(r['direction_correct_0p1'] for r in rows),
                          'genes_lower_mae_than_no_change':sum(s[model]['mae_log2']<s['no_change']['mae_log2'] for s in metrics.values())}
    return {'genes':size,'points':5*size,'methods':methods}


def evaluate(path,expected_sha):
    raw = path.read_bytes()
    need(sha(raw)==expected_sha, 'FORECAST_SHA')
    compartments,ids,old = locked_inputs()
    forecasts = panel_forecasts(json.loads(raw),compartments)
    verify_annotation(archive(old['assays']['rpkm']),ids)
    old_counts = old['assays']['counts']
    need(old_counts['library_columns']==COLUMNS and old['minutes']==MINUTES,'COHORT_MATCH')
    counts = read_targets(archive(old_counts),ids)
    factors = old_counts['size_factors']
    summary,scored = {},{}
    for symbol, gene_id in ids.items():
        obs = observation(counts[symbol],factors) if symbol in counts else {}
        excluded = []
        if symbol not in counts:
            excluded.append('missing_raw_count_row')
        elif obs['zero_mean_minutes']:
            excluded.append('zero_normalized_group_mean')
        for model,values in forecasts[symbol].items():
            if values is None:
                excluded.append('undefined_'+model+'_fold')
        summary[symbol] = {'id':gene_id,'compartment':compartments[symbol],**obs,'exclusion':excluded}
        if not excluded:
            scored[symbol] = gene_metrics(obs['fold'],forecasts[symbol])
            summary[symbol]['scores'] = scored[symbol]
    need(counts['DUSP6']==old_counts['target_counts'] and
         summary['DUSP6']['mean_normalized_count']==old_counts['mean_normalized_count'] and
         summary['DUSP6']['fold']==old_counts['fold'], 'PREVIOUS_DUSP6_NOT_REPRODUCED')
    groups = {'other_genes':[s for s in scored if s!='DUSP6'],'previous_DUSP6':['DUSP6'],'all':list(scored),
              'other_cytoplasmic':[s for s in scored if s!='DUSP6' and compartments[s]=='Cytoplasm'],
              'other_nuclear':[s for s in scored if s!='DUSP6' and compartments[s]=='Nucleus']}
    return {'series':'GSE69822','forecast_filename':path.name,'forecast_sha256':expected_sha,
            'scorer_sha256':sha(Path(__file__).read_bytes()),'input_sha256':PINS,'minutes':MINUTES,
            'counts_sha256':old_counts['compressed_sha256'],'rpkm_mapping_sha256':old['assays']['rpkm']['compressed_sha256'],
            'count_factor_genes':old_counts['factor_genes'],'wt_library_columns':COLUMNS,'size_factors':factors,
            'dusp6_exact_assay_replay':True,'gene_count':len(summary),'scored':len(scored),'genes':summary,
            'summaries':{k:aggregate({s:scored[s] for s in members if s in scored}) for k,members in groups.items()}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast',type=Path,required=True)
    parser.add_argument('--forecast-sha256',required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.forecast,args.forecast_sha256),separators=(',',':'),allow_nan=False))
