"""Prospectively evaluate a Stage I-trained RNA response in two untouched early assays."""
import argparse
import gzip
import math
from collections import defaultdict

from score_dusp6_gse69822 import COLUMNS, MINUTES, RPKM_HEADER_SHA, count_summary, sha as bytes_sha
from score_gse69822_regulated_rna import read_targets
import score_flat90_transfer as first

RESERVE = {
    'GSE69822':dict(minutes=MINUTES,deprivation_hours=18,bolus_nM=1.56,reference='own_0h'),
    'GSE53405':dict(minutes=first.exon.CONFIG['GSE53405'][0],deprivation_hours=18,bolus_nM=1.56,reference='own_0h'),
}
COVERAGE = first.RESULTS/'flat90_reserve_coverage.json'
SEAL = first.RESULTS/'flat90_reserve_freeze.json'
COMPARATOR = first.RESULTS/'flat90_zeisel_half_linear.json.gz'
PROTOCOL = first.ROOT/'docs/FLAT90_RNA_RESERVE_PROTOCOL.md'


def author_mapping(pairs, roster):
    by_id, by_name = defaultdict(set), defaultdict(set)
    for identifier,symbol in pairs:
        by_id[identifier].add(symbol)
        by_name[symbol].add(identifier)
    return {g:r['id'] for g,r in roster.items() if not r['quarantine'] and by_id[r['id']] and
            by_id[r['id']].issubset(r['accepted_symbols']) and all(by_name[s]=={r['id']} for s in by_id[r['id']])}


def reserve_coverage(raw, reg):
    prior = first.read_json(first.RESULTS/'gse69822_dusp6_score.json')['assays']['rpkm']
    path = first.verified(raw,prior['url'].split('/')[-1],prior['compressed_sha256'])
    # Only the identity prefix is retained. The RPKM and deviation fields are never decoded.
    with gzip.open(path,'rb') as stream:
        first.require(bytes_sha(next(stream))==RPKM_HEADER_SHA,'Unexpected author mapping header')
        pairs = set()
        for line in stream:
            stable_id,symbol,_ = line.split(None,2)
            pairs.add((stable_id.decode().split('.')[0],symbol.decode()))
    keep = author_mapping(pairs,reg['genes'])
    return dict(author_sha256=prior['compressed_sha256'],stage1_registration_sha256=first.sha(first.REG),
                staged_author_ids=keep,exon_genes=sorted(g for g,r in reg['genes'].items()
                       if r['core_probes'] and not r['quarantine']))


def reserve_models(original, amendment, candidate, series, spec, genes):
    models = first.registered_forecast(original,series,spec,genes)
    first.require(candidate not in set(models)|{'no_change','persistence','zeisel_half_linear'},'Expected a separate arm')
    first.require(all(amendment[k]==original[k] for k in
                  ('series','rna_minutes','deprivation_hours','bolus_nM','reference')), 'Different refinement protocol')
    panel = amendment['models'][candidate]
    first.require(set(panel)==set(genes),'Incomplete refined roster')
    for row in panel.values():
        values = row['rna_fold']
        first.require(len(values)==len(spec['minutes']) and values[0]==1 and
                      all(math.isfinite(v) and v>0 for v in values), 'Invalid refinement')
    models[candidate] = panel
    return models


def zeisel_linear(zeisel_times, values, elapsed, train):
    if any(v is None for v in values):
        return 2**(.5*train*min(elapsed/1440,1.))
    for left,right in zip(range(len(values)-1),range(1,len(values))):
        t0,t1 = zeisel_times[left],zeisel_times[right]
        if t0<=elapsed<=t1:
            fraction = (elapsed-t0)/(t1-t0)
            return 2**(.5*((1.-fraction)*values[left]+fraction*values[right]))
    raise ValueError('Comparators must stay inside Zeisel observation times')


def files(series):
    return [first.RESULTS/f'flat90_{series.lower()}_{name}.json.gz' for name in ('forecast','refinement')]


def freeze(candidate, reg):
    zeisel_path = first.RESULTS/'flat90_gse24391_score.json.gz'
    zeisel = first.read_json(zeisel_path)
    comparator,inputs = {}, {}
    for series,spec in RESERVE.items():
        parent,amend = files(series)
        reserve_models(first.read_json(parent),first.read_json(amend),candidate,series,spec,reg['genes'])
        inputs[series] = {p.name:first.sha(p) for p in (parent,amend)}
        comparator[series] = {g:{'rna_fold':[zeisel_linear(zeisel['minutes'],zeisel['genes'][g]['observed_log2'],t,r['train_log2'])
                                            for t in spec['minutes']]} for g,r in reg['genes'].items()}
    first.save(COMPARATOR,comparator)
    return dict(assays=inputs,candidate=candidate,scorer_sha256=first.sha(first.Path(__file__)),
                stage1_scorer_sha256=first.sha(first.Path(first.__file__)),registration_sha256=first.sha(first.REG),
                protocol_sha256=first.sha(PROTOCOL),coverage_sha256=first.sha(COVERAGE),zeisel_score_sha256=first.sha(zeisel_path),
                comparator_sha256=first.sha(COMPARATOR))


def kiselev(raw, reg):
    previous_path = first.RESULTS/'gse69822_dusp6_score.json'
    assays = first.read_json(previous_path)['assays']
    inputs = {kind:first.verified(raw,study['url'].split('/')[-1],study['compressed_sha256'])
              for kind,study in assays.items()}
    reads = gzip.decompress(inputs['counts'].read_bytes())
    published = gzip.decompress(inputs['rpkm'].read_bytes()).splitlines(keepends=True)
    first.require(bytes_sha(published[0])==RPKM_HEADER_SHA, 'Published RPKM header changed')
    coverage = first.read_json(COVERAGE)
    first.require(coverage==reserve_coverage(raw,reg),'Reserved cohort identities changed')
    mapping = coverage['staged_author_ids']
    quant = read_targets(reads,mapping)
    factors = count_summary(reads)['size_factors']
    first.require(factors==assays['counts']['size_factors'],'WT normalization differs from archived normalization')
    lookup = {identifier:g for g,identifier in mapping.items()}
    rpkm = defaultdict(dict)
    for line in published[1:]:
        row = line.split()
        g = lookup.get(row[0].decode().split('.')[0])
        if g is None or row[2]!=b'WT':
            continue
        minute, value = int(row[3]), float(row[4])
        first.require(minute in MINUTES and minute not in rpkm[g] and math.isfinite(value) and value>=0,'RPKM quantity')
        rpkm[g][minute] = value
    obs, details, sensitivity = {}, {}, {'published_RPKM':{}}
    sample_times = [t for t in MINUTES for _ in range(3)]
    for g,r in reg['genes'].items():
        obs[g] = first.folds_by_time(quant[g],factors,sample_times) if g in quant else [None]*len(MINUTES)
        details[g] = dict(stable_id=r['id'],counts=quant.get(g),author_identity_verified=g in mapping)
        if not all(v is not None for v in obs[g]):
            details[g]['exclusion'] = (r['quarantine'] or ('Author identity unconfirmed' if g not in mapping else
                                       'Missing count row or zero group mean'))
        if set(rpkm[g])==set(MINUTES):
            sensitivity['published_RPKM'][g] = first.folds_by_time([rpkm[g][t] for t in MINUTES],[1.]*len(MINUTES),MINUTES)
    return obs,details,sensitivity,dict(columns=COLUMNS,minutes=sample_times,size_factors=factors,
        previous_normalization_sha256=first.sha(previous_path),source_sha256={k:first.sha(p) for k,p in inputs.items()})


def evaluate(raw, series, reg, seal):
    parent,amend = files(series)
    models = reserve_models(first.read_json(parent),first.read_json(amend),seal['candidate'],series,RESERVE[series],reg['genes'])
    models['zeisel_half_linear'] = first.read_json(COMPARATOR)[series]
    if series=='GSE69822':
        obs,details,variants,source = kiselev(raw,reg)
    else:
        obs,details,variants,source = first.read_exon(raw,reg,series)
    selected = [g for g,r in reg['genes'].items() if not r['quarantine']]
    times = RESERVE[series]['minutes']
    windows = list(range(1,len(times)))
    scores = first.score_subset(models,obs,selected,windows)
    each = {t:first.score_subset(models,obs,selected,[i]) for i,t in enumerate(times) if i}
    sensitivities = {}
    for scenario,curves in variants.items():
        subset = [g for g in selected if g in curves]
        # Both Lauriola labels have shared observations only through 60 minutes.
        through = windows[:3] if series=='GSE53405' else windows
        sensitivities[scenario] = first.score_subset(models,curves,subset,through)
    for g,values in obs.items():
        details[g]['observed_log2'] = values
    return dict(series=series,minutes=times,registered_n=len(reg['genes']),resolved_n=len(selected),
                summaries={'complete_curve':scores,'per_minute':each},sensitivity=sensitivities,
                genes=details,source=source,seal=seal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['register','freeze','score'])
    parser.add_argument('raw',type=first.Path)
    parser.add_argument('--candidate')
    parser.add_argument('--series',choices=list(RESERVE))
    args = parser.parse_args()
    reg = first.read_json(first.REG)
    if args.operation=='register':
        first.save(COVERAGE,reserve_coverage(args.raw,reg))
        return
    first.require(args.candidate is not None,'Declare the candidate name')
    seal = freeze(args.candidate,reg)
    if args.operation=='freeze':
        first.save(SEAL,seal)
    else:
        first.require(first.read_json(SEAL)==seal and args.series is not None,'Both reserve forecasts must be frozen')
        first.save(first.RESULTS/f'flat90_{args.series.lower()}_score.json.gz', evaluate(args.raw,args.series,reg,seal))


if __name__=='__main__':
    main()
