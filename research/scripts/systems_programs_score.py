"""Cross-program prediction with two fully excluded-source estimators."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_cascade_issue import EXTERNAL, LABELS, REFERENCE, RNA
from scripts.systems_cascade_score import (CASCADE, MEASUREMENT, groups, manchester,
    prepare, verify_auxiliary, verify_issues)
from scripts.systems_observation_field import roster
from scripts.systems_transfer_field import (REPO, TRANSFER_PINS, build_field, combine, digest,
    duplicates, losses, metrics, summarize, write_report)

SERIES = {**LABELS,EXTERNAL:'Manchester'}
PAPERS = {'626':('tri_transfer',28),'627':('reg_response',14)}
NOMINEES = [value[0] for value in PAPERS.values()]
PINS = {
    "626": {
        "Kiselev": "c8c6e35aff2115e38b1cfae619d7082f3bd2835243140ecb70bed924f18ec79f",
        "Weizmann": "421d2198117422719dbf2d57fe0f0b731b0b09f0e66b6647ed42057a4530915b",
        "Manchester": "291d762effa5e78304584d4b4ad6d93b07a410f04e77ba26a03c8229abe0c02b"
    },
    "627": {
        "Kiselev": "9d3c89b7ff9eb55b782487497c32161cc26af5650bf55272f739d4ddf2715b19",
        "Weizmann": "3b82c3c253e2caacb7b9e257de92c965279e9be5ee799595baff6a0562743551",
        "Manchester": "b3f55c23f061afd0a446ff4ae313d40aa0e06bf5ac1e18b79258decefc007e43"
    }
}
PLAN = 'ad28dd622ee21445acac4eac9b664415a4c2fc13ec267b8d3c9fb25c45e83bd0'
CONTROLS = '9a742ffcc238d726c39c0c88440f7c1e1d1e17abcb4b80aa8d19d680b326e683'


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


def attach(trial,labels,packets,genes,times):
    y,p,c = trial
    titles = np.asarray(labels)
    previous = dict(genes=genes,minutes=times,names=titles,predictions=p)
    _,_,names,values = combine([previous,*packets])
    return (y,values,c),names


def scopes(group,labels,n):
    if group.startswith('Manchester_'):
        return {'expanded':labels}
    return {'matched':labels[-n:],'expanded':labels}


def assemble(folders,scope,pins):
    records = authenticate(folders)
    verify_issues(folders['621'])
    if scope=='original':
        if set(pins)!={'608','611','612','616'}:
            raise ValueError('Incomplete original reference')
        trials,_,previous,design = prepare(folders,{**TRANSFER_PINS,**pins,'621':CASCADE})
    elif scope=='external':
        trials,_,previous,design = manchester(folders,CONTROLS)
    else:
        raise ValueError('Unrecognized test')
    packed = {}
    for k in trials:
        series = k if scope=='original' else EXTERNAL
        lab = SERIES[series]
        if series not in packed:
            packets = []
            with np.load(folders['621']/lab/(series+'.npz')) as file:
                genes,times = file['genes'],file['minutes']
            for family in PINS:
                with np.load(folders[family]/lab/(series+'.npz')) as file:
                    packet = dict(file)
                np.testing.assert_array_equal(packet['names'],records[family,lab]['models'])
                packets.append(packet)
            packed[series] = genes,times,packets
        genes,times,packets = packed[series]
        np.testing.assert_array_equal(times,design[k]['minutes'])
        trials[k],names = attach(trials[k],previous,packets,genes,times)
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
    if digest(REPO/'docs/repeat_systems_programs_plan.md')!=PLAN:
        raise ValueError('Plan changed')
    scope,pins = run['scope'],run['additional']
    assess(args.output,scope,pins,*assemble(folders,scope,pins))
