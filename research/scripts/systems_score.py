"""Evaluate the frozen MCF10A molecular trajectories and held-program predictions."""
import argparse
import csv
import gzip
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from scripts.systems_transfer_issue import assay, load_design, RNA
from scripts.systems_cell_bridge import ISSUE
from scripts.systems_cell_issue import digest, REPO
from vhcell.systems_comparison import compare, group_losses, diagnostics

TRANSFER = {"Kiselev":"30bf41d2034b06d1c53591abfc1239d2c459925fc0a13cb025fe7a79ccd6179c","Weizmann":"f425966ff6f3a978c12eb534a11cb151bb83c4ccfff3dbd290359d99eec9d7c5"}
PROTEIN = '08dfca4502b220033310d8dad44f302e10b31611a7b57ba344aa2dab8d2d329c'


def panel(symbols, truth, catalog, modeled, curves, extend):
    """Expand to the coding assay roster using no change where a transcript is absent."""
    index = {name:i for i,name in enumerate(modeled)}
    if len(index)!=len(modeled) or len(set(symbols))!=len(symbols) or curves.shape[1:]!=(len(index),truth.shape[1]):
        raise ValueError('Misaligned or ambiguous labels')
    included = [i for i,g in enumerate(symbols) if g in catalog and (extend or g in index)]
    output = np.zeros((len(curves), len(included), truth.shape[1]))
    chrom = np.array([catalog[symbols[i]] for i in included])
    for j,i in enumerate(included):
        if symbols[i] in index:
            output[:,j] = curves[:,index[symbols[i]]]
    return truth[included],output,chrom


def mixtures(labels, curves):
    """Preserve every individual and distinct pair. Keep nominee-based pairs separate."""
    assert labels[-1]=='joint'
    n = len(labels)-1
    field = n + 3*n*(n-1)//2
    new = np.empty((field+1+3*n,*curves.shape[1:]))
    new[:n] = curves[:n]
    names = list(labels[:n])
    def add(i,j):
        for weight in (.25,.5,.75):
            new[len(names)] = weight*curves[i]+(1-weight)*curves[j]
            names.append(f'{int(100*weight)}%:{labels[i]}+{labels[j]}')
    for i,j in combinations(range(n),2):
        add(i,j)
    assert len(names)==field
    new[field] = curves[-1]
    names.append('joint')
    for i in range(n):
        add(i,n)
    assert len(names)==len(new)
    return names,new,field


def resample(trials, labels, nominee, competitors, seed, draws=16384):
    roster = sorted(set.union(*(set(c[np.isfinite(y).any(1)]) for y,p,c in trials)))
    parts = []
    for y,p,c in trials:
        valid = np.isfinite(y).any(1)
        parts.append(group_losses(y[valid],p[:,valid],c[valid],roster))
    sums, counts = (np.stack(group) for group in zip(*parts,strict=True))
    rows = compare(sums,counts,labels,nominee,competitors,draws=draws,seed=seed)
    for row in rows:
        row['chromosomes'] = roster
    return rows


def metrics(trial, names, times):
    obs,pred,_ = trial
    return {name:{'pooled':diagnostics(obs, item),
                  'clocks':{str(t):diagnostics(obs[:,j],item[:,j]) for j,t in enumerate(times)}}
            for name,item in zip(names,pred,strict=True)}


def coding_catalog(prior):
    path = prior/'sources/hgnc_complete_set.txt'
    issued = json.loads((prior/'issued/issued.json').read_bytes())
    if digest(path)!=issued['sources'][path.name]:
        raise ValueError('Wrong HGNC catalog')
    with path.open() as stream:
        return {r['symbol']:r['location'].split('p')[0].split('q')[0]
                for r in csv.DictReader(stream,delimiter='\t')
                if r['status']=='Approved' and r['locus_group']=='protein-coding gene'}


def score_simulation(prior, rna, protein):
    issued = prior/'issued'
    if digest(issued/'issued.json') != ISSUE:
        raise ValueError('Unrecognized mechanistic release')
    manifest = json.loads((issued/'issued.json').read_bytes())
    catalog = coding_catalog(prior)
    banks = {}
    for mode in manifest['modes']:
        path = issued/(mode+'.npz')
        assert digest(path)==manifest['files'][path.name]
        with np.load(path) as f:
            if not banks:
                modeled = f['genes']
                lookup = {int(t):i for i,t in enumerate(f['minutes'])}
            np.testing.assert_array_equal(modeled,f['genes'])
            np.testing.assert_array_equal(f['minutes'], manifest['minutes'])
            banks[mode] = {k:f[k] for k in ('rna','protein')}
    report = dict(issued=ISSUE, assays=[RNA,PROTEIN],scores={})
    for folder,pin,readout in ((rna,RNA,'rna'),(protein,PROTEIN,'protein')):
        design, hashes = load_design(folder,pin)
        if readout=='protein':
            design = {'protein':design}
        for series,entry in design.items():
            genes,times,y = assay(folder,series,entry,hashes)
            curves = np.stack([bank[readout][[lookup[t] for t in times]].T for bank in banks.values()])
            masks = {'modeled':(np.ones(len(genes),bool),False),'coding':(np.ones(len(genes),bool),True)}
            if readout=='protein':
                assert digest(folder/'score_only/quality.npz') == hashes['score_only/quality.npz']
                with np.load(folder/'score_only/quality.npz') as f:
                    np.testing.assert_array_equal(genes,f['genes'])
                    masks['psm3'] = f['psm3'].astype(bool),False
            for key,(mask,extend) in masks.items():
                sample = panel(genes[mask],y[mask],catalog,modeled,curves,extend)
                summaries = metrics(sample,list(banks),times)
                # Compare the full system with every control, and every variant against zero.
                rows = resample([sample],list(banks),'full',{k:[k] for k in banks if k!='full'},594)
                for k in banks:
                    if k not in ('full','zero'):
                        rows += resample([sample],list(banks),k,{'zero':['zero']},594)
                report['scores'][series+'_'+key] = dict(metrics=summaries,comparisons=rows,
                        genes=len(sample[0]),measured_genes=int(np.isfinite(sample[0]).any(1).sum()))
                primary = next(item for item in rows if item['comparison']=='zero')
                print(series,key,len(sample[0]),primary['gain_pct'],primary['lower_pct_97_5'],
                      primary['upper_pct_97_5'],flush=True)
    return report


def score_transfer(folder, prior, rna):
    design, hashes = load_design(rna,RNA)
    catalog = coding_catalog(prior)
    output = dict(issued=TRANSFER,assays=RNA,comparisons={},metrics={})
    for lab,pin in TRANSFER.items():
        path = folder/lab
        assert digest(path/'issued.json') == pin
        receipt = json.loads((path/'issued.json').read_bytes())
        assert all(digest(REPO/k)==v for k,v in receipt['code'].items())
        assert set(receipt['sources'])=={k for k,v in design.items() if v['lab']!=lab}
        assert set(receipt['outputs'])=={k for k,v in design.items() if v['lab']==lab}
        trials = []
        for series,stamp in receipt['outputs'].items():
            packet = path/(series+'.npz')
            assert digest(packet)==stamp
            symbols,times,y = assay(rna,series,design[series],hashes)
            with np.load(packet) as f:
                names = f['names'].tolist()
                assert names == receipt['models']
                np.testing.assert_array_equal(f['minutes'],times)
                sample = panel(symbols,y,catalog,f['genes'],f['predictions'],False)
            assert len(sample[0])==5618
            output['metrics'][series] = metrics(sample,names,times)
            choices,values,n = mixtures(names,sample[1])
            trials.append((sample[0],values,sample[2]))
            if len(receipt['outputs'])>1:
                output['comparisons'][series] = transfer_comparisons(trials[-1:],choices,n,names)
        output['comparisons'][lab] = transfer_comparisons(trials,choices,n,names)
    return output


def transfer_comparisons(trials, labels, n, names):
    groups = {'field':labels[:n], 'individuals':names[:-1],'extended':labels[:n]+labels[n+1:]}
    groups.update({k:[k] for k in labels if k!='joint'})
    rows = resample(trials,labels,'joint',groups,600)
    if rows[0]['gain']>0:
        rows.extend(resample(trials,labels,'joint',{'repeat':labels[:n]},600,65536))
    # These direct mechanism tests compare a predictor with its own ablation.
    for model,disabled in [('inverse','uncoupled'),('inverse','shuffled'),
                           ('forest','plain_forest'),('mixture','common_half'),('mixture','without_null')]:
        take = [labels.index(model),labels.index(disabled)]
        subset = [(y,p[take],c) for y,p,c in trials]
        rows.extend(resample(subset,[model,disabled],model,{disabled:[disabled]},600))
    print(rows[0]['winner'],rows[0]['gain_pct'],rows[0]['lower_pct_97_5'],rows[0]['upper_pct_97_5'],flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('transfer','simulation'))
    for key in ('prior','rna','protein','folder'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    if args.stage=='simulation':
        report = score_simulation(args.prior,args.rna,args.protein)
        target = args.prior
    else:
        report = score_transfer(args.folder,args.prior,args.rna)
        target = args.folder
    filename = target/'comparisons.json.gz'
    with filename.open('xb') as f:
        f.write(gzip.compress(json.dumps(report,allow_nan=False).encode(),mtime=0))
    print('Scores',digest(filename))
