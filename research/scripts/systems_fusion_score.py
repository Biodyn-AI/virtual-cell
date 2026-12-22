"""Assess conditional distributions with fixed source and annotation checks."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import systems_waves_score as previous
from scripts.systems_waves_score import (CASCADE, CONTROLS, EXTERNAL, MEASUREMENT, RNA,
    REFERENCE, REPO, SERIES, attach, build_field, digest, duplicates, groups, losses, metrics,
    roster, summarize, verify_auxiliary, write_report)

PAPERS = {**previous.PAPERS,'636':('fusion_response',16)}
NOMINEES = ['fusion_response']
PINS = {**previous.PINS,'636':{
    "Kiselev": "0a4908a0d9a613a3218e191d7cb09fbd3d9378d1d6ac3aa6fb06bea5656255cf",
    "Weizmann": "1bb231447fb23a80bde4af91a7676e3913d2f56f0e04c5dfd996d67b544bdfbf",
    "Manchester": "0808f4c2c1084a80442517b8037a88f2b3dc583b96d27f3f97a3d0f8b5436b3f"
}}
EXTRAS = {
    'chromatin/issued/priors.npz':'bf13fbe0d78c53e161584415041862351eb34dcf663d34ad2db36784891df401',
    'stability/issued_v2/stability.npz':'4381cbf1a76a4ee1362edfd187101db7da97ae560b594def99ab42b1c445247e',
}
PLAN = '59042e8a9e52d4195fdfd6eca6fbcb4097073f14e189e2471044a1961a72329e'


def scopes(group,labels,n):
    if group.startswith('Manchester_'):
        return {'expanded':labels}
    return {'context':labels[-16:], 'matched':labels[-n:], 'expanded':labels}


def checked_roles(record,lab,family,size):
    if family=='636' and record.get('contexts')!=EXTRAS:
        raise ValueError('Unverified annotations')
    sources = sorted(k for k in SERIES if SERIES[k]!=lab)
    held = sorted(set(SERIES)-set(sources))
    manchester = EXTERNAL in sources
    names = record['models']
    key = PAPERS[family][0]
    if (record['receiver']!=lab or sorted(record['sources'])!=sources or not held
            or sorted(record['held'])!=held or sorted(record['outputs'])!=held
            or record['input']!=RNA or record['references']!=REFERENCE
            or record['count_source']!=('GSE69822' if 'GSE69822' in sources else None)
            or record['manchester']!=(MEASUREMENT if manchester else None)
            or record['manchester_array']!=('y' if manchester else None)
            or record['nominee']!=key or key not in names or len(set(names))!=size
            or len(names)!=size or not all(k.startswith(key[:4]) for k in names)):
        raise ValueError('Training split, metrology or forecast labels differ from registration')


def authenticate(folders):
    records = {}
    for family,stamps in PINS.items():
        labels = None
        for lab,pin in stamps.items():
            root = folders[family]/lab
            if digest(root/'issued.json')!=pin:
                raise ValueError('Wrong registered model')
            record = json.loads((root/'issued.json').read_bytes())
            checked_roles(record,lab,family,PAPERS[family][1])
            verify_auxiliary(record)
            if (any(digest(REPO/k)!=v for k,v in record['code'].items()) or
                    any(digest(root/(k+'.npz'))!=h for k,h in record['outputs'].items())
                    or (labels is not None and record['models']!=labels)):
                raise ValueError('Inconsistent release')
            records[family,lab] = record
            labels = record['models']
    return records


def assemble(folders,scope,pins):
    records = authenticate(folders)
    trials,labels,design = previous.assemble(folders,scope,pins)
    packed = {}
    for key in trials:
        series = key if scope=='original' else EXTERNAL
        lab = SERIES[series]
        if series not in packed:
            with np.load(folders['626']/lab/(series+'.npz')) as file:
                genes,times = file['genes'],file['minutes']
            packets = []
            for family in ('636',):
                with np.load(folders[family]/lab/(series+'.npz')) as file:
                    packet = dict(file)
                np.testing.assert_array_equal(packet['names'],records[family,lab]['models'])
                packets.append(packet)
            packed[series] = genes,times,packets
        genes,times,packets = packed[series]
        np.testing.assert_array_equal(times,design[key]['minutes'])
        trials[key],names = attach(trials[key],labels,packets,genes,times)
    return trials,names,design


def assess(out,scope,pins,trials,labels,design):
    overview = dict(scope=scope,pins=PINS,earlier=pins,controls=CONTROLS,cascade=CASCADE,
                    models=labels,summary={},files={},metrics={},duplicates={})
    out.mkdir()
    for key,trial in trials.items():
        overview['metrics'][key] = metrics(trial,labels,design[key]['minutes'])
        overview['duplicates'][key] = duplicates(labels,trial[1])
    width = sum(n for k,n in PAPERS.values())
    for group,keys in groups(scope).items():
        chrom = roster(trials,keys)
        for subset,methods in scopes(group,labels,width).items():
            tag = group+'_'+subset
            titles,spec = build_field(methods)
            ids = [labels.index(k) for k in methods]
            print(tag,len(titles),flush=True)
            entries = []
            for key in keys:
                y,p,c = trials[key]
                entries.append(losses(y,p[ids],c,chrom,spec))
            rows = summarize(entries,titles,spec,NOMINEES,611)
            report = dict(comparisons=rows,models=methods,chromosomes=chrom,seed=611,
                losses=[dict(series=k,counts=n.tolist(),sums=v.tolist())
                        for k,(v,n) in zip(keys,entries,strict=True)])
            folder = out/tag
            folder.mkdir()
            write_report(folder,report)
            overview['files'][tag] = digest(folder/'comparisons.json.gz')
            overview['summary'][tag] = [r for r in rows if r['comparison'] in methods
                                         or r['comparison'] in ('field','own_pairs')]
            del report,rows,entries
    write_report(out,overview)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    run = json.loads(args.spec.read_bytes())
    folders = {k:Path(v) for k,v in run['folders'].items()}
    if digest(REPO/'docs/repeat_systems_fusion_test_plan.md')!=PLAN:
        raise ValueError('Plan changed')
    scope,pins = run['scope'],run['additional']
    assess(args.output,scope,pins,*assemble(folders,scope,pins))
