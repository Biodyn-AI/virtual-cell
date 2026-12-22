"""Freeze E2F1-dependent transcript responses and transfer the measured input to held-out cultures."""
import argparse
import csv
import gzip
from math import log2
from pathlib import Path
import re
from statistics import mean

from score_flat90_transfer import ROOT, RESULTS, read_json, require, save, sha

MATRIX = 'GSE296085_WNNXD7-expression-matrix.tsv.gz'
DIRECT = 'GSE296085_WNNXD7-MCF10A_EV_12hr_dox_vs_MCF10A_E2F1_12hr_dox-dge.csv.gz'
SOURCE_HASHES = {MATRIX:'27bedb2947fa36a26a78a6400b863f31ad3d7fb16f565d78aca02c3c43c9e69f',
                 DIRECT:'3011724d83f87f3275eaa113ded2b72bf0793f54a16c1a1ec2196030e6beb538'}
SAMPLES = {1:'9973313', 2:'9973308', 3:'9973314', 4:'9973318', 5:'9973310',
           6:'9973316', 7:'9973311', 8:'9973317', 9:'9973319', 10:'9973312'}
PROMOTERS = ['CCNA2','CCNE1','CDC25A','CDK1']
PLAN = ROOT/'docs/E2F1_INDUCTION_TRANSFER_PROTOCOL.md'
FREEZE = RESULTS/'e2f1_induction_conditional_freeze.json.gz'
SCORE = RESULTS/'e2f1_induction_conditional_score.json.gz'
ROSTER = RESULTS/'flat90_gupta_stock_freeze.json'
KOBERLIN = [RESULTS/f'{prefix}_gse254479_score.json.gz' for prefix in ('flat90','e2f_cycle')]


def donor_effect(cpm):
    # Within each line, subtract its own baseline before removing the matched vector response.
    return [log2(cpm[5+i]/cpm[2+i])-log2(cpm[3+i]/cpm[1+i]) for i in (0,5)]


def scaled_prediction(effect, fdr, driver, observed_driver):
    if driver is None or min(driver)<1:
        return None
    keep = effect[0]*effect[1]>0 and min(map(abs,effect))>=.25 and fdr<=.05
    response = mean(effect) if keep else 0.
    return [response*max(0.,min(1.,x/mean(driver))) for x in observed_driver]


def panel_accuracy(observed, forecasts, roster):
    genes = sorted(g for g in roster if g in observed and forecasts.get(g) is not None)
    if not genes:
        return dict(genes=[], mean=None, by_replicate=[])
    def accuracy(pairs):
        return dict(constant_mae=mean(abs(y) for y,h in pairs),
                    conditional_mae=mean(abs(y-h) for y,h in pairs),
                    genes_improved=sum(abs(y-h)<abs(y) for y,h in pairs))
    return dict(genes=genes, mean=accuracy([(mean(observed[g]),mean(forecasts[g])) for g in genes]),
                by_replicate=[accuracy([(observed[g][i],forecasts[g][i]) for g in genes])
                              for i in range(len(observed[genes[0]]))])


def read_matrix(path, identities, donor_only):
    symbols = {ens:g for g,ens in identities.items()}
    rows = {}
    with gzip.open(path,'rt') as handle:
        for row in csv.DictReader(handle,delimiter='\t'):
            g = symbols.get(row['gene_id'].split('.')[0])
            if g is None:
                continue
            require(g not in rows and row['gene_name']==g, 'Ambiguous gene identity for '+g)
            # Only the designated input may see complete-medium measurements while fitting.
            keep = [i for i in SAMPLES if not donor_only or g=='E2F1' or i not in (4,9)]
            rows[g] = {kind:{i:float(row[f'WNNXD7_{i}_{kind}']) for i in keep} for kind in ('count','cpm')}
    require(set(rows)==set(identities),'Incomplete stable gene roster in expression matrix')
    return rows


def observed_curve(record, pair):
    samples = [i+j for i in pair for j in (0,5)]
    if min(record['count'][i] for i in samples)<10 or min(record['cpm'][i] for i in samples)<=0:
        return None
    a,b = pair
    return [log2(record['cpm'][a+i]/record['cpm'][b+i]) for i in (0,5)]


def paired_koeberlin(records, factors, index, gene):
    values=records[gene]['raw_counts']
    if values is None or any(v is None for v in values):
        return None
    j=3*index
    if min(values[:3]+values[j:j+3])<10:
        return None
    return [log2(values[j+i]/factors[j+i])-log2(values[i]/factors[i]) for i in range(3)]


def study_context():
    broad, cycle = [read_json(p) for p in KOBERLIN]
    require(broad['minutes']==cycle['minutes']==[0,540,720,900] and
            cycle['biological_labels']==[1,2,3]*4,'Changed Köberlin assay timing or pairing')
    return ({**broad['genes'], **cycle['genes']},cycle['size_factors'])


def freeze(raw):
    for file,digest in SOURCE_HASHES.items():
        require(sha(raw/file)==digest,'Changed deposited file '+file)
    sample_hashes={}
    for index,accession in SAMPLES.items():
        meta=raw/f'GSM{accession}.soft'
        description=re.search(r'^!Sample_description = WNNXD7_(\d+)_(\d+)\.(.+)$',meta.read_text(),re.M)
        require(description and int(description[1])==int(description[2])==index and
                'MCF10A_' in description[3], 'Changed sample mapping')
        sample_hashes[meta.name]=sha(meta)
    spec=read_json(ROSTER)
    native=read_json(RESULTS/'native_rna_141_score.json.gz')['genes']
    ids={**spec['target_ids'], **{g:native[g]['id'] for g in PROMOTERS}}
    panels={'formerly_flat':sorted(set(spec['target_ids'])-{'E2F1'}),
            'repeat_misses':sorted(set(spec['repeat_misses'])-{'E2F1'}), 'cycle_promoters':PROMOTERS}
    rows=read_matrix(raw/MATRIX,ids,True)
    mapped={en:g for g,en in ids.items()}
    fdr={}
    with gzip.open(raw/DIRECT,'rt') as stream:
        for r in csv.DictReader(stream):
            g=mapped.get(r['EnsemblID'].split('.')[0])
            if g:
                require(g not in fdr and r['gene_name']==g,"Ambiguous DGE row")
                fdr[g]=float(r['FDR'])
    raw_effects={g:donor_effect(v['cpm']) for g,v in rows.items()
                 if min(v['count'][i] for i in (1,2,3,5,6,7,8,10))>=10 and
                 min(v['cpm'][i] for i in (1,2,3,5,6,7,8,10))>0 and g in fdr}
    primary_driver=raw_effects.get('E2F1')
    secondary_driver=observed_curve(rows['E2F1'],(5,3))
    history,factors=study_context()
    inputs=dict(medium_vs_dox=observed_curve(rows['E2F1'],(4,3)),
                medium_vs_zero=observed_curve(rows['E2F1'],(4,1)))
    for index,hour in enumerate((9,12),start=1):
        inputs[f'koeberlin_{hour}h']=paired_koeberlin(history,factors,index,'E2F1')
    donors={'registered':primary_driver,'same_clock_sensitivity':secondary_driver}
    forecasts={arm:{k:{g:scaled_prediction(raw_effects[g],fdr[g],donor,driver) if driver else None
                       for g in sorted(set(raw_effects)-{'E2F1'})} for k,driver in inputs.items()}
               for arm,donor in donors.items()}
    return dict(ids=ids,panels=panels,donor_log2=raw_effects,donor_fdr=fdr,drivers=inputs,
                donor_drivers=donors,driver_row=rows['E2F1'],
                forecasts=forecasts,source_sha256={**SOURCE_HASHES,**sample_hashes},
                historical_sha256={p.name:sha(p) for p in KOBERLIN},plan_sha256=sha(PLAN),
                scorer_sha256=sha(Path(__file__)),roster_sha256=sha(ROSTER))


def score(raw):
    locked=read_json(FREEZE)
    require(sha(PLAN)==locked['plan_sha256'] and sha(Path(__file__))==locked['scorer_sha256'] and
            sha(raw/MATRIX)==locked['source_sha256'][MATRIX] and
            all(sha(p)==locked['historical_sha256'][p.name] for p in KOBERLIN), 'Frozen inputs changed')
    rows=read_matrix(raw/MATRIX,locked['ids'],False)
    history,factors=study_context()
    observed={}
    for k,pair in [('medium_vs_dox',(4,3)),('medium_vs_zero',(4,1))]:
        observed[k]={g:curve for g,v in rows.items() if (curve:=observed_curve(v,pair)) is not None}
    for index,hour in enumerate((9,12),start=1):
        observed[f'koeberlin_{hour}h']={g:curve for g in locked['ids'] if
                                        (curve:=paired_koeberlin(history,factors,index,g)) is not None}
    return dict(freeze_sha256=sha(FREEZE),observed_log2=observed,
                scores={arm:{k:{label:panel_accuracy(curves,predictions[k],genes)
                                for label,genes in locked['panels'].items()} for k,curves in observed.items()}
                        for arm,predictions in locked['forecasts'].items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze','score'])
    parser.add_argument('source_directory',type=Path)
    args=parser.parse_args()
    if args.action=='freeze':
        save(FREEZE,freeze(args.source_directory))
    else:
        save(SCORE,score(args.source_directory))
