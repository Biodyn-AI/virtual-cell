"""Assess 24-hour protein forecasts conditional on separately measured McLean RNA."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.systems_feedback_score import (PINS, REPO, PROTEIN, assay, bank, benchmarks, chromosome,
    coding_catalog, digest, load_design, summarize, write_report)
from vhcell.systems_comparison import compare, diagnostics
from vhcell.systems_field import build_field, losses

CONTEXT = '378edda7a8448453a25f2b3eafc554772ce2015a674b97934b5f3fc44fd9a362'
PLAN = 'cbb4d9e698f8e680b6d8c055cdf0cd1fe3a5057201440ff184eb8d455f3e26de'


def extend(assay_genes,modeled,rows):
    location = dict(zip(modeled,range(len(modeled)),strict=True))
    if len(location)!=len(modeled) or rows.shape[1]!=len(modeled) or len(set(assay_genes))!=len(assay_genes):
        raise ValueError('Ambiguous alignment')
    output = np.zeros((len(rows),len(assay_genes)))
    for i,g in enumerate(assay_genes):
        if g in location:
            output[:,i] = rows[:,location[g]]
    return output


def collapse(prior,current):
    for k in set(prior)&set(current):
        if not np.array_equal(prior[k],current[k]):
            raise ValueError(f'Inconsistent control {k}')
    return {**prior,**current}


def tied(forecasts):
    aliases = [k for k,v in forecasts.items()
               if k!='translation' and np.array_equal(v,forecasts['translation'])]
    labels = [k for k in forecasts if k not in aliases]
    return labels,np.stack([forecasts[k] for k in labels]),aliases


def fields(labels,values,direct,conditional):
    """Count all distinct numerical curves and retain labeled rivals within each family."""
    names,spec = build_field(labels)
    groups = dict(single=[],direct=[],linear=[],conditional=[])
    unique = set()
    for label,(i,j,w) in zip(names,spec,strict=True):
        curve = w*values[i]+(1-w)*values[j]
        curve[curve==0.] = 0.
        unique.add(sha256(curve.tobytes()).digest())
        pair = {labels[i],labels[j]}
        if 'translation' in pair:
            continue
        if i==j:
            groups['single'].append(label)
            if label.startswith('rna_') and label[4:].isdigit():
                groups['linear'].append(label)
        if pair.issubset(direct):
            groups['direct'].append(label)
        if pair.issubset(conditional):
            groups['conditional'].append(label)
    return groups,len(unique)


def panel_report(y,predictions,c,direct,conditional):
    labels,p,aliases = tied(predictions)
    names,spec = build_field(labels)
    groups,unique = fields(labels,p,direct,conditional)
    roster = sorted(set(c))
    t,n = losses(y[:,None],p[:,:,None],c,roster,spec)
    rows = summarize([(t,n)],names,spec,['translation'],614)
    for count in sorted(set(r['draws'] for r in rows)):
        rows.extend(compare(t[None],n[None],names,'translation',groups,draws=count,seed=614))
    return dict(observed=len(y),models=labels,expanded=len(names),unique=unique,aliases=aliases,
                metrics={k:diagnostics(y,v) for k,v in predictions.items()},comparisons=rows,
                chromosomes=roster,counts=n.tolist(),sums=t.tolist())


def score(folders,pin,out):
    d = folders['614']/'issued'
    if digest(d/'issued.json')!=pin or digest(REPO/'docs/repeat_systems_translation_test_plan.md')!=PLAN:
        raise ValueError('Changed issuance or protocol')
    receipt = json.loads((d/'issued.json').read_bytes())
    if digest(d/'protein.npz')!=receipt['files']['protein.npz']:
        raise ValueError('Changed bank')
    with np.load(d/'protein.npz') as f:
        packet = dict(f)
    names = packet['names'].tolist()
    genes = packet['genes']
    if (len(genes)!=7245 or len(names)!=len(set(names)) or names[-1]!='translation'
            or packet['predictions'].shape!=(len(names),7245,1) or packet['minutes'].tolist()!=[1440]
            or not np.isfinite(packet['predictions']).all()):
        raise ValueError('Incomplete conditional panel')
    conditional = dict(zip(names,packet['predictions'][:,:,0],strict=True))
    pins = {**PINS,'606':CONTEXT}
    modeled,index,stored = bank(folders,pins)
    earlier = benchmarks(stored)
    assert len(earlier)==43
    direct = dict(zip(earlier,extend(genes,modeled,np.stack([stored[k]['protein'][index[1440]]
                                                          for k in earlier])),strict=True))
    assert set(direct)&set(conditional)=={'zero','601.full','603.full'}
    combined = collapse(direct,conditional)
    np.testing.assert_array_equal(packet['modeled'],np.isin(genes,modeled))
    np.testing.assert_array_equal(packet['matched'],packet['modeled'] & packet['finite_rna'])
    assert packet['matched'].sum()==2760
    catalog = coding_catalog(folders['594'])
    chrom = np.array([chromosome(catalog[g]) for g in genes])
    design,hashes = load_design(folders['597'],PROTEIN)
    symbols,times,y = assay(folders['597'],'protein',design,hashes)
    np.testing.assert_array_equal(genes,symbols)
    clock, = np.flatnonzero(times==1440)
    y = y[:,clock]
    report = dict(issued=pin,direct=pins,protein=PROTEIN,panels={},diagnostics={})
    masks = {'matched':packet['matched'],'all':np.ones(len(y),bool),
             'outside':packet['finite_rna']&~packet['modeled']}
    for key,mask in masks.items():
        valid = mask & np.isfinite(y)
        print(key,int(valid.sum()),flush=True)
        predictions = {name:v[valid] for name,v in combined.items()}
        panel = panel_report(y[valid],predictions,chrom[valid],set(direct),set(conditional))
        panel['eligible'] = int(mask.sum())
        report['panels'][key] = panel
        for label in ('rna_measured','protein_measured','span_known','demand','finite_rna'):
            observed = packet[label]
            if observed.dtype!=bool or observed.shape!=valid.shape:
                raise ValueError(f'Malformed mask {label}')
            for on in (True,False):
                take = valid & (observed==on)
                report['diagnostics'][f'{key}.{label}.{on}'] = dict(n=int(take.sum()),
                    metrics={name:diagnostics(y[take],v[take]) for name,v in combined.items()}
                    if take.sum()>=2 else {})
    write_report(out,report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ('594','597','601','603','606','614')
    for key in keys:
        parser.add_argument('d'+key,type=Path)
    parser.add_argument('pin')
    parser.add_argument('out',type=Path)
    args = vars(parser.parse_args())
    score({key:args['d'+key] for key in keys},args['pin'],args['out'])
