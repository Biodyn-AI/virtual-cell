"""Keep cadherin and the APC/C cofactor on separate experimental RNA coordinates."""
import argparse
import csv
import gzip
import json
from hashlib import sha256
from math import log2
from pathlib import Path
from statistics import mean

from score_dusp6_gse282654 import SAMPLES
from score_flat90_transfer import read_counts, verified
from score_gse69822_regulated_rna import observation, read_targets, verify_annotation

ROOT = Path(__file__).resolve().parents[1]/'results'
TARGETS = {'CDH1':'ENSG00000039068','FZR1':'ENSG00000105325'}
TIMES = {'GSE254479':[0,540,720,900],'GSE69822':[0,15,40,90,180,300]}


def projections(ratios,minutes):
    # This comparator has no assignment to the mixed-identity SBML state.
    if ratios.keys()!=TARGETS.keys():
        raise ValueError('Require one ratio per distinct transcript identity')
    return {symbol:[0.5*log2(ratio)*min(t/1440,1) for t in minutes] for symbol,ratio in ratios.items()}


def freeze(raw):
    prior = json.loads((ROOT/'gse282654_dusp6_score.json').read_bytes())
    path = verified(raw,'GSE282654_MDD_ligandCombination_RNAseq_counts_allGene.csv.gz',prior['input_compressed_sha256'])
    ratios = {}
    arms = {}
    with gzip.open(path,'rt') as stream:
        for row in csv.DictReader(stream):
            gene = row['hgnc_symbol']
            if gene not in TARGETS:
                continue
            if TARGETS[gene]!=row['ensembl_gene_id'] or gene in ratios:
                raise ValueError('Nonunique or conflicting McLean gene')
            arms[gene] = {arm:[float(row[s['column']])/prior['size_factors'][s['column']]
                               for s in SAMPLES if s['group']==arm] for arm in ('EGF','PBS')}
            ratios[gene] = mean(arms[gene]['EGF'])/mean(arms[gene]['PBS'])
    return dict(ensembl=TARGETS,development_normalized_counts=arms,development_24h_fold=ratios,
                empirical_log2_forecast={k:projections(ratios,v) for k,v in TIMES.items()},minutes=TIMES,
                denominator='own time zero in each external experiment',source_SHA256=prior['input_compressed_sha256'])


def evaluate(raw,lock_path,expected_sha):
    body = lock_path.read_bytes()
    if sha256(body).hexdigest()!=expected_sha:
        raise ValueError('Sealed predictions changed')
    lock = json.loads(body)
    groups = {'genes':{g:dict(count_symbol=g,quarantine=None) for g in TARGETS}}
    measured,_,_,_ = read_counts(raw,groups)
    obs = {'GSE254479':measured}
    kase = json.loads((ROOT/'gse69822_dusp6_score.json').read_bytes())
    def payload(key):
        assay = kase['assays'][key]
        path = verified(raw,assay['url'].rsplit('/',1)[1],assay['compressed_sha256'])
        return gzip.decompress(path.read_bytes())
    verify_annotation(payload('rpkm'),TARGETS)
    observed = read_targets(payload('counts'),TARGETS)
    obs['GSE69822'] = {g:[log2(x) for x in observation(observed[g],kase['assays']['counts']['size_factors'])['fold']]
                        for g in TARGETS}
    metrics = {}
    for series,rows in obs.items():
        metrics[series] = {}
        for gene,curve in rows.items():
            forecast = lock['empirical_log2_forecast'][series][gene]
            metrics[series][gene] = dict(observed_fold=[2**v for v in curve],
                empirical_MAE=mean(abs(p-o) for p,o in zip(forecast[1:],curve[1:],strict=True)),
                constant_MAE=mean(abs(o) for o in curve[1:]),
                first_post_baseline_log2_skill=abs(curve[1])-abs(curve[1]-forecast[1]))
    return dict(lock_SHA256=expected_sha,metrics=metrics,model_identity='separate empirical observables, no SBML coupling')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_root',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--forecast',type=Path)
    parser.add_argument('--forecast-sha256')
    args = parser.parse_args()
    report = evaluate(args.source_root,args.forecast,args.forecast_sha256) if args.forecast else freeze(args.source_root)
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
