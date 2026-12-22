"""Score the fixed TP53 RNA forecasts in deposited array and RNA-seq experiments."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from neural_transfer_v2_tp53 import evaluate
from ucla_npc_score import digest


def annotation(path):
    """Keep one-symbol transcript clusters with no alternate cluster for the symbol."""
    unambiguous={}
    with gzip.open(path,'rt') as stream:
        for row in csv.DictReader(stream,delimiter='\t'):
            entries=[part.split(' // ') for part in row['gene_assignment'].split(' /// ')]
            if all(len(entry)>=2 and entry[1] not in {'','---'} for entry in entries):
                names={entry[1].strip() for entry in entries}
                if len(names)==1:
                    unambiguous[row['ID']]=names.pop()
    copies=Counter(unambiguous.values())
    return {probe:g for probe,g in unambiguous.items() if copies[g]==1}


def array_effects(directory):
    probe_symbols=annotation(directory/'GPL17692_platform_table.tsv.gz')
    path=directory/'GSE141989_series_matrix.txt.gz'
    with gzip.open(path,'rt') as stream:
        rows=(row for row in csv.reader(stream,delimiter='\t') if row); title=None
        for row in rows:
            if row[0]=='!Sample_title':title=row[1:]
            if row[0]=='!series_matrix_table_begin':break
        head=next(rows)
        if head!=['ID_REF']+[f'GSM421742{i}' for i in range(4,10)]:
            raise ValueError('Unexpected array accessions')
        expected=[f'NES cells transduced with {group} shRNA, biological replicate {rep}' for group in ('Control','p53') for rep in (1,2,3)]
        if title!=expected:raise ValueError('Unexpected array sample labels')
        contrasts={}
        for row in rows:
            if row[0]=='!series_matrix_table_end':break
            if row[0] in probe_symbols:
                vals=np.array(row[1:],float)
                contrasts[probe_symbols[row[0]]]=vals[3:]-vals[:3]
    return contrasts


def read_cpm(path):
    unique={}
    total=0;duplicates=set()
    with gzip.open(path,'rt') as stream:
        for gene,value in csv.reader(stream,delimiter='\t'):
            if gene.startswith('__'):continue
            count=int(value)
            if count<0:raise ValueError('Negative count')
            total+=count
            if gene in unique:duplicates.add(gene)
            unique[gene]=count
    return {g:np.log2(1+1e6*v/total) for g,v in unique.items() if g not in duplicates},total


def knockout_effects(directory,state):
    stems={'G1':[5738,5739,5744,5745],'diff':[5722,5723,5728,5729]}[state]
    profiles=[];totals={}
    for number,arm in zip(stems,('NTC_A','NTC_B','TP53_A','TP53_B')):
        gsm=f'GSM326{number}'
        path=directory/f'{gsm}_{state}_{arm}.HTSeqCts.txt.gz'
        prof,totals[gsm]=read_cpm(path);profiles.append(prof)
    common=set.intersection(*(set(prof) for prof in profiles))
    return {g:[profiles[2][g]-profiles[0][g],profiles[3][g]-profiles[1][g]] for g in common},totals


def score(directory,seal_path,output):
    seal=json.loads(seal_path.read_text())
    bank=directory/'forecasts.npz'
    if digest(bank)!=seal['forecast_sha256']:raise ValueError('Unregistered forecasts')
    with np.load(bank) as f:
        names=f['methods'].tolist();genes=f['genes'].tolist();pred=f['predictions']
    effects={'GSE141989_shRNA':array_effects(directory)}
    summaries={};totals={}
    for state in ('G1','diff'):
        profile,depths=knockout_effects(directory,state)
        effects['GSE116970_'+state]=profile;totals.update(depths)
    for k,prof in effects.items():
        index=np.array([i for i,g in enumerate(genes) if g in prof])
        selected=[genes[i] for i in index]
        observed=np.array([prof[g] for g in selected]).T
        summary=evaluate(selected,observed,names,pred[:,index])
        summary['paired_control_minus_intervention_TP53_log2']=(-np.array(prof['TP53'])).tolist()
        # These descriptive checks use the same registered readouts and contrasts.
        # A pair of arm-level contrasts can differ through either cells or controls.
        summary['between_contrast_spearman']=[float(spearmanr(observed[a],observed[b]).statistic)
                                              for a in range(len(observed)) for b in range(a)]
        with_edges=pred[names.index('consensus_regulon'),index]
        without_edges=pred[names.index('reproducible_half'),index]
        delta=np.abs(without_edges-observed.mean(0))-np.abs(with_edges-observed.mean(0))
        changed=with_edges!=without_edges
        summary['regulon_ablation']={'genes_with_a_prediction_change':int(changed.sum()),
                                     'all_genes_mae_gain':float(delta.mean()),
                                     'changed_genes_mae_gain':float(delta[changed].mean())}
        summaries[k]=summary
    joint={}
    for name in names:
        u5=[summaries['GSE116970_'+s]['methods'][name] for s in ('G1','diff')]
        sh=summaries['GSE141989_shRNA']['methods'][name]
        joint[name]={}
        for metric in ('mae','spearman'):
            u5score=float(np.mean([score[metric] for score in u5]))
            joint[name]['U5_'+metric]=u5score
            joint[name]['across_study_'+metric]=(u5score+sh[metric])/2
    source_files=[p for p in directory.glob('*.gz') if p.name.startswith(('GPL17692','GSM326','GSE141989'))]
    info=dict(forecast_sha256=digest(bank),conditions=summaries,method_averages=joint,raw_gene_count_depths=totals,
              receiving_source_sha256={p.name:digest(p) for p in sorted(source_files)})
    output.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('directory','seal_path','output'):
        parser.add_argument(arg,type=Path)
    score(**vars(parser.parse_args()))
