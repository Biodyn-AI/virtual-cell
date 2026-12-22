"""Score a prospectively protected feedback profile in the unopened Amit array reserve."""
import argparse
import csv
import gzip
import math
from statistics import median

import score_flat90_transfer as first
from score_flat90_reserve import reserve_models, zeisel_linear
from score_gse6784_pulses import FAMILY, MATRIX, MINUTES, SAMPLES, TITLES, detection_calls

SERIES = 'GSE6784'
CANDIDATE = 'flat90_erk_attenuated'
TRANSIENT = 'flat90_transient'
SPEC = dict(minutes=MINUTES,bolus_nM=3.12,deprivation_hours=24,reference='own_0h')
REG = first.RESULTS/'flat90_amit_registration.json.gz'
SEAL = first.RESULTS/'flat90_amit_freeze.json'
RAMP = first.RESULTS/'flat90_amit_zeisel_interpolation.json.gz'
UPSTREAM = ['BRAF','RAF1','MAP2K1','MAP2K2','MAPK1','MAPK3','RPS6KA2','RPS6KA3','RPS6KA4']


def models_and_seal(genes):
    paths = [first.RESULTS/f'flat90_gse6784_{suffix}.json.gz' for suffix in ('forecast','refinement','attenuation')]
    original,transient,feedback = paths
    models = reserve_models(first.read_json(original),first.read_json(feedback),CANDIDATE,SERIES,SPEC,genes)
    old = reserve_models(first.read_json(original),first.read_json(transient),TRANSIENT,SERIES,SPEC,genes)
    models[TRANSIENT] = old[TRANSIENT]
    zeisel_path = first.RESULTS/'flat90_gse24391_score.json.gz'
    zeisel = first.read_json(zeisel_path)
    ramp = {g:{'rna_fold':[zeisel_linear(zeisel['minutes'],zeisel['genes'][g]['observed_log2'],t,r['train_log2'])
                             for t in MINUTES]} for g,r in genes.items()}
    first.save(RAMP,ramp)
    models['zeisel_half_linear'] = ramp
    return models,dict(forecasts={p.name:first.sha(p) for p in [*paths,RAMP]},array_registration_sha256=first.sha(REG),
                       native_registration_sha256=first.sha(first.REG),zeisel_score_sha256=first.sha(zeisel_path),
                       protocol_sha256=first.sha(first.ROOT/'docs/FLAT90_AMIT_RESERVE.md'),
                       scorer_sha256=first.sha(first.Path(__file__)))


def aggregate_probes(probes, signals, n):
    keep = [p for p in probes if p in signals and min(signals[p])>0]
    curves = [[math.log2(x/signals[p][0]) for x in signals[p]] for p in keep]
    return ([median(v) for v in zip(*curves)] if keep else [None]*n),keep


def read_matrix(path, selected):
    signals,meta = {},{}
    with gzip.open(path,'rt') as stream:
        reader = csv.reader(stream,delimiter='\t')
        for row in reader:
            if row==['!series_matrix_table_begin']:
                break
            if row and row[0] in ('!Sample_title','!Sample_geo_accession','!Sample_platform_id'):
                meta[row[0]]=row[1:]
        first.require(meta=={'!Sample_title':TITLES,'!Sample_geo_accession':SAMPLES,'!Sample_platform_id':['GPL571']*13}
                      and next(reader)==['ID_REF',*SAMPLES], 'Amit sample titles, platform or columns differ')
        for row in reader:
            if row==['!series_matrix_table_end']:
                break
            if row[0] in selected:
                first.require(len(row)==14 and row[0] not in signals,'Duplicate or malformed Amit probe')
                values = [float(v) for v in row[1:8]]
                first.require(all(math.isfinite(v) for v in values),'Nonfinite Amit intensity')
                signals[row[0]] = values
    return signals


def evaluation(raw, genes, models, seal):
    mapping = first.read_json(REG)
    first.require(mapping['protocol_sha256']==seal['protocol_sha256'],'Amit protocol changed')
    matrix = first.verified(raw,MATRIX[0].split('/')[-1],MATRIX[2])
    family = first.verified(raw,FAMILY[0].split('/')[-1],FAMILY[2])
    signals = read_matrix(matrix,{p for row in mapping['probes'].values() for p in row['primary']})
    selected = {p:p for p in signals}
    calls = detection_calls(family.read_bytes(),signals,selected)
    obs,detected,details = {},{},{}
    for g,r in genes.items():
        probes = mapping['probes'].get(g,{}).get('primary',[])
        observed,positive = aggregate_probes(probes,signals,len(MINUTES))
        strict = [p for p in positive if calls[p]==['P']*len(MINUTES)]
        obs[g],detected[g] = observed,aggregate_probes(strict,signals,len(MINUTES))[0]
        details[g] = dict(observed_log2=observed,positive_probes=positive,all_present_probes=strict,
                          missing=[p for p in probes if p not in signals],nonpositive=[p for p in probes if p in signals and p not in positive])
        if not positive:
            details[g]['exclusion']=r['quarantine'] or 'No unique primary probe with a complete positive signal trajectory'
    resolved = sorted(mapping['entrez'])
    full = list(range(1,len(MINUTES)))
    return dict(series=SERIES,minutes=MINUTES,registered_n=len(genes),identity_resolved_n=len(resolved),
                source={'matrix_sha256':MATRIX[2],'family_sha256':FAMILY[2],'samples':SAMPLES[:7]},
                genes=details,seal=seal,summaries=dict(complete_curve=first.score_subset(models,obs,resolved,full),
                    all_present=first.score_subset(models,detected,resolved,full),
                    upstream=first.score_subset(models,obs,UPSTREAM,full),
                    per_minute={t:first.score_subset(models,obs,resolved,[i]) for i,t in enumerate(MINUTES) if i}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['freeze','score'])
    parser.add_argument('raw',type=first.Path)
    args = parser.parse_args()
    genes = first.read_json(first.REG)['genes']
    models,seal = models_and_seal(genes)
    if args.operation=='freeze':
        first.save(SEAL,seal)
    else:
        first.require(seal==first.read_json(SEAL),'Amit forecasts or metadata differ from seal')
        first.save(first.RESULTS/'flat90_gse6784_score.json.gz',evaluation(args.raw,genes,models,seal))


if __name__=='__main__':
    main()
