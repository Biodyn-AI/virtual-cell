"""Cross-program assessment of promoter recovery and transferable covariances."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts import systems_programs_score as previous
from scripts.systems_programs_score import (CASCADE, CONTROLS, EXTERNAL, MEASUREMENT, RNA,
    REFERENCE, REPO, SERIES, attach, build_field, digest, duplicates, groups, losses, metrics,
    roster, scopes, summarize, verify_auxiliary, write_report)

PAPERS = {**previous.PAPERS,'633':('pulse_response',15),'635':('cov_transfer',14)}
NOMINEES = [PAPERS[k][0] for k in ('633','635')]
PINS = {**previous.PINS,**{
    "633": {
        "Kiselev": "0c13698c721d9306bf5d610d03271c07c040ca674554b32176a24c53cf624ac6",
        "Weizmann": "84463c735ee58a1d4795e7cdf185410c9af7bea26899dc39bf8c73dfd82e0fee",
        "Manchester": "8d924fee3a48a620f71d8bba081be273399e99aea708edaeaadf8ee8a26468ab"
    },
    "635": {
        "Kiselev": "5e596323080d7551e41c7ca76a43534d57b87501e86aaddabec1a209fc42d23b",
        "Weizmann": "c8e8d2017b905ebace868e31b1a04e285adc1d0955696a48f097acbf820f925e",
        "Manchester": "c65817dd0574aa1cfb8136e6f90c6fde36c385d3bb791bd521b6fdb982629d0e"
    }
}}
PLAN = '197bedfc89a73a1cb64ab29f07efa584470806b833440b693064fda13dad0ff3'


def checked_roles(record,lab,family,size):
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
            for family in ('633','635'):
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
    if digest(REPO/'docs/repeat_systems_waves_plan.md')!=PLAN:
        raise ValueError('Plan changed')
    scope,pins = run['scope'],run['additional']
    assess(args.output,scope,pins,*assemble(folders,scope,pins))
