"""Score precomputed EGFR inhibition trajectories against the GSE23135 Illumina RNA time course."""
import argparse
import csv
import gzip
from math import isfinite
from pathlib import Path
from statistics import mean

from score_flat90_transfer import REG, RESULTS, read_json, require, save, sha
from simulate_egfr_kinase_block import FREEZE, PROTOCOL, ROSTER, TIMES, sample_probe_curve

FILES={'GPL6255.soft':'1172bca4a8e2b891f0fcb605c7058c5557c1ebf6aea4f8738248ad74949bc1a2',
       'series_matrix.txt.gz':'be3de35bd2cb52eb8b4a3d42f974e1be736efb2c3748aa64de1f5ca832d5f9d7',
       'raw.txt.gz':'819a1c40208634e9fe9645d6dfd0950e66e40d733cecaadc4a93923ed6dffcda'}
SAMPLES=[f'GSM{i}' for i in range(569943,569959)]
HOURS=list(range(0,46,3))


def after_marker(stream, marker):
    for line in stream:
        if line.strip()==marker:
            return
    raise ValueError('Source table marker missing: '+marker)


def probe_records(raw, genes):
    aliases=read_json(REG)['genes']
    owners={}
    for g in genes:
        for name in aliases[g]['accepted_symbols']:
            owners.setdefault(name,set()).add(g)
    probes={}
    with (raw/'GPL6255.soft').open() as stream:
        after_marker(stream,'!platform_table_begin')
        for r in csv.DictReader(stream,delimiter='\t'):
            if r['ID']=='!platform_table_end':
                break
            target=owners.get(r['SYMBOL'],set())
            if len(target)==1:
                require(r['ID'] not in probes,'Repeated Illumina target identifier')
                probes[r['ID']]=dict(gene=next(iter(target)),symbol=r['SYMBOL'],accession=r['GB_ACC'])
    detected={}
    with gzip.open(raw/'raw.txt.gz','rt') as stream:
        for r in csv.DictReader(stream,delimiter='\t'):
            probe=r['ID_REF']
            if probe not in probes or owners.get(r['SYMBOL'],set())!={probes[probe]['gene']}:
                continue
            require(probe not in detected,'Repeated raw probe row')
            p=[float(r[s+'.Detection Pval']) if r[s+'.Detection Pval'] not in ('','NA','null') else 1. for s in SAMPLES]
            require(all(isfinite(v) and 0<=v<=1 for v in p),'Invalid probe detection probability')
            detected[probe]=p
    values={}
    with gzip.open(raw/'series_matrix.txt.gz','rt') as stream:
        titles=None
        for line in stream:
            if line.startswith('!Sample_title'):
                titles=next(csv.reader([line],delimiter='\t'))[1:]
            if line.strip()=='!series_matrix_table_begin':
                break
        require(titles==[f'Gefitinib-treated_MCF10A_{h}hour' for h in HOURS],'Reported RNA schedule changed')
        reader=csv.DictReader(stream,delimiter='\t')
        require(reader.fieldnames==['ID_REF',*SAMPLES],'Changed sample order')
        for r in reader:
            probe=r['ID_REF']
            if probe in detected:
                require(probe not in values,'Repeated normalized probe row')
                measurements=[]
                for i,s in enumerate(SAMPLES):
                    if r[s] in ('','NA','null'):
                        detected[probe][i]=1.
                        measurements.append(0.)
                    else:
                        measurements.append(float(r[s]))
                require(all(isfinite(v) for v in measurements),'Nonfinite deposited signal')
                values[probe]=measurements
    by_gene={g:[] for g in genes}
    for probe,y in values.items():
        by_gene[probes[probe]['gene']].append((y,detected[probe]))
    return by_gene,{p:{**probes[p],'detection_p':detected[p],'deposited_log2':y} for p,y in values.items()}


def forecast_arms(locked):
    take=[TIMES.index(h*60) for h in HOURS]
    predictions={}
    for file,r in locked['runs'].items():
        for arm,a in r['arms'].items():
            key=f'{r["conditioning_h"]}h_{r["protein_scenario"]}_{r["tolerance"]:g}_{arm}'
            predictions[key]={g:[v[i] for i in take] for g,v in a['rna_log2'].items()}
    roster=read_json(ROSTER)['target_ids']
    return {**predictions,'constant':{g:[0.]*len(HOURS) for g in roster}}


def summarize(predict, observed, roster, slots):
    errors={}
    for g in roster:
        available=[i for i in slots if observed[g][i] is not None]
        if available:
            errors[g]={arm:mean(abs(values[g][i]-observed[g][i]) for i in available) for arm,values in predict.items()}
    return dict(eligible=len(errors),mae={a:mean(r[a] for r in errors.values()) if errors else None for a in predict},
                wins={a:sum(r[a]<r['constant'] for r in errors.values()) for a in predict})


def score(raw):
    locked=read_json(FREEZE)
    require(sha(PROTOCOL)==locked['sources_sha256'][PROTOCOL.name] and locked['minutes']==TIMES,
            'Independent forecast or protocol changed')
    for file,digest in FILES.items():
        require(sha(raw/file)==digest,'Changed deposited file '+file)
    require('#VALUE = Log2-transformed, quantile-normalized signal' in (raw/'sample.soft').read_text(),
            'RNA measurement scale not confirmed')
    spec=read_json(ROSTER)
    genes=sorted(spec['target_ids'])
    records,used=probe_records(raw,genes)
    pred=forecast_arms(locked)
    panels={'all':genes,'persistent':spec['repeat_misses']}
    out={}
    for cutoff,complete,label in [(0.01,True,'primary'),(.05,True,'all_clocks_p05'),(.01,False,'each_clock_p01')]:
        observed={g:sample_probe_curve(records[g],cutoff,complete) for g in genes}
        group_scores={}
        for panel,roster in panels.items():
            group_scores[panel]={'all_post':summarize(pred,observed,roster,range(1,len(HOURS))),
                'each_hour':{str(h):summarize(pred,observed,roster,[i]) for i,h in enumerate(HOURS) if i}}
        out[label]=dict(observed_log2=observed,scores=group_scores)
    losses={}
    for g,v in out['primary']['observed_log2'].items():
        if None not in v[1:]:
            losses[g]={k:mean(abs(pred[k][g][i]-v[i]) for i in range(1,len(HOURS))) for k in pred}
    return dict(study='GSE23135',hours=HOURS,registered_n=len(genes),assay_files=FILES,
                source_probe_records=used,assay_scores=out,primary_gene_mae=losses,forecast_sha256=sha(FREEZE),
                gene_registry_sha256=sha(REG),scorer_sha256=sha(Path(__file__)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    save(RESULTS/'egfr_kinase_block_gse23135_score.json.gz',score(cli.parse_args().source))
