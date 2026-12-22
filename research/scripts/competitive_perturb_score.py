"""Compare the released virtual cell, published PRnet checkpoint and empirical LINCS donors."""
import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from lineage_clock import load, save
from competitive_perturb_targets import rna_targets


def probe_symbol(assignment):
    symbols=set()
    for match in assignment.split(' /// '):
        fields=match.split(' // ')
        if len(fields)<2 or fields[1] in ('','---'): return None
        symbols.add(fields[1])
    return symbols.pop() if len(symbols)==1 else None


def relative_occupancy(dose,reference,kd):
    if min(dose,reference,kd)<=0: raise ValueError('Positive micromolar doses required')
    return (dose/(dose+kd))/(reference/(reference+kd))


def attenuate(logfold,occupancy_ratio):
    return float(np.log2(1+occupancy_ratio*np.expm1(np.log(2.)*logfold)))


def michigan(raw):
    hashes={'GSE155570_family.soft.gz':'119346b20635684723d6dbdb9c0ceefcd5055e8c9eb512daefa602709caeca57',
            'GSE155570_series_matrix.txt.gz':'b7b5e0cbf0a594620314d80c364d9e25146744d91abebf4c98d88c92d914c755'}
    for name,expected in hashes.items():
        if sha256((raw/name).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Michigan source changed: {name}')
    symbol={}
    with gzip.open(raw/'GSE155570_family.soft.gz','rt') as source:
        for line in source:
            if line.startswith('!platform_table_begin'): break
        header=next(source).rstrip().split('\t')
        column=header.index('gene_assignment')
        for line in source:
            if line.startswith('!platform_table_end'): break
            fields=line.rstrip('\r\n').split('\t')
            gene=probe_symbol(fields[column])
            if gene: symbol[fields[0]]=gene
    by_gene={line:defaultdict(list) for line in ('MCF7','T47D')}
    with gzip.open(raw/'GSE155570_series_matrix.txt.gz','rt') as source:
        for row in csv.reader(source,delimiter='\t'):
            if not row: continue
            if row[0]=='!Sample_title': titles=row[1:]
            if row[0]=='!series_matrix_table_begin': break
        groups={}
        for line,arm in [('MCF7','parental'),('T47D','vehicle')]:
            controls=[titles.index(f'{line}_{arm}_rep{i}') for i in (1,2,3)]
            drug=[titles.index(f'{line}_palbo_16hour_rep{i}') for i in (1,2,3)]
            groups[line]=(controls,drug)
        rows=csv.reader(source,delimiter='\t')
        header=next(rows)
        if len(header)!=1+len(titles): raise ValueError('Unexpected sample columns')
        for row in rows:
            if not row: continue
            if row[0]=='!series_matrix_table_end': break
            gene=symbol.get(row[0])
            if gene is None: continue
            values=np.asarray(row[1:],float)
            for line,(control,drug) in groups.items():
                c,t=values[control],values[drug]
                # The leave-one-out diagnostic drops one well from each arm in every combination.
                differences=[t.mean()-c.mean(),*(np.delete(t,i).mean()-np.delete(c,j).mean()
                                                  for i in range(3) for j in range(3))]
                by_gene[line][gene].append(differences)
    return {line:{g:np.median(v,axis=0) for g,v in rows.items()} for line,rows in by_gene.items()}


def metrics(observed,predictions):
    obs=np.asarray(observed,float); pred=np.asarray(predictions,float)
    strong=np.abs(obs)>=.25
    correlation=float(spearmanr(obs,pred).statistic) if np.ptp(obs) and np.ptp(pred) else None
    return dict(n=len(obs),mae=float(np.mean(np.abs(pred-obs))),spearman=correlation,
                n_magnitude_025=int(strong.sum()),direction_agreement=(
                    float(np.mean(np.sign(pred[strong])==np.sign(obs[strong]))) if strong.any() else None))


def compare(raw, source, exported, results):
    pr=load(source); mich=michigan(raw)
    previous=load(results/'rb_rna_lineage_scores.json.gz')['panels']
    day5=load(results/'rb_rna_day5_scores.json.gz')['panels']['median_ratio']['all']['genes']
    gene_rows={}; panels={}
    occup=load(results/'rb_response_frozen.json.gz')['all_doses']['parameters']['occupancy']['log_scale']
    kd=.011/(10**occup)
    hashes={}
    program=json.loads((exported/'MCF7-forecast.json').read_bytes())['gene_order']
    rna=rna_targets(raw,set(pr['predictions']['0.5']['prnet'])|set(program))
    for line in ('MCF7','T47D'):
        path=exported/f'{line}-forecast.json'
        hashes[line]=sha256(path.read_bytes()).hexdigest()
        output=json.loads(path.read_bytes())
        native={h:dict(zip(output['gene_order'],vals)) for h,vals in zip(output['hours'],output['log2_treated_over_vehicle'])}
        for clock,dose in [(16,.075 if line=='MCF7' else .04),(48,.5),*([(120,1.)] if line=='MCF7' else [])]:
            tag=f'{line}_{clock}h'
            if clock==16:
                observed={g:float(v[0]) for g,v in mich[line].items()}
            else:
                rows=previous[line]['2']['median_ratio']['genes'] if clock==48 else day5
                observed=rna[(line,clock)]
                if not all(g in observed and abs(r['observed']-observed[g])<1e-10 for g,r in rows.items()):
                    raise ValueError('Expanded landmark observations differ from the frozen 90-gene panel')
            methods={k:dict(v) for k,v in pr['predictions'][str(dose)].items()}
            methods['prnet_fixed_05']=pr['predictions']['0.5']['prnet']
            methods['constant']={g:0. for g in observed}
            if clock==48:
                methods['external_rna_donor']={g:float(np.log2((2**r['forecast']['wt_donor_025']+
                    2**r['forecast']['wt_donor_05'])/2)) for g,r in rows.items()}
            elif clock==120:
                methods['external_rna_donor']={g:r['forecast']['interpolate_log'] for g,r in rows.items()}
            methods['virtual_cell']=native[clock]
            methods['virtual_cell_occupancy']={g:attenuate(v,relative_occupancy(min(dose,.5),.5,kd))
                                               for g,v in native[clock].items()}
            overlap=sorted(set(native[clock])&set(methods['prnet'])&set(observed))
            if 'external_rna_donor' in methods:
                overlap=[g for g in overlap if g in methods['external_rna_donor']]
            methods['virtual_plus_lincs']={g:(methods['virtual_cell_occupancy'][g]+methods['lincs_measured'][g])/2 for g in overlap}
            gene_rows[tag]={g:dict(observed=observed[g],forecast={k:v[g] for k,v in methods.items() if g in v})
                            for g in sorted(set(observed)&(set(native[clock])|set(methods['prnet'])))}
            panels[tag]={}
            for name,cover,choices in [('shared',overlap,list(methods)),
                    ('virtual_genes',sorted(set(observed)&set(native[clock])),['constant','virtual_cell','virtual_cell_occupancy']),
                    ('observed_landmarks',sorted(set(observed)&set(methods['prnet'])),
                     ['constant','prnet','prnet_sampled','prnet_fixed_05','prnet_zero_dose_corrected','lincs_measured'])]:
                o=np.array([observed[g] for g in cover]); summary={}
                for k in choices:
                    forecast=np.array([methods[k][g] for g in cover])
                    score=metrics(o,forecast)
                    if clock==16:
                        folds=np.array([mich[line][g][1:] for g in cover])
                        score['leave_one_each_arm_mae_range']=[float(v) for v in
                            (np.min(np.abs(folds-forecast[:,None]).mean(axis=0)),
                             np.max(np.abs(folds-forecast[:,None]).mean(axis=0)))]
                    summary[k]=score
                panels[tag][name]=summary
    return dict(harvard_occupancy_Kd_uM=kd,virtual_cell_file_sha256=hashes,
                prnet_frozen_sha256=sha256(source.read_bytes()).hexdigest(),genes=gene_rows,panels=panels)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('raw','prnet_forecasts','virtual_forecasts','results','output'):cli.add_argument(name,type=Path)
    a=cli.parse_args()
    save(a.output,compare(a.raw,a.prnet_forecasts,a.virtual_forecasts,a.results))
