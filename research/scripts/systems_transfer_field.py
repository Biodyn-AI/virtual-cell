"""Compare historical laboratory transfers with noise and biological controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from scripts.systems_feedback_score import PINS, chromosome, summarize, write_report
from scripts.systems_score import (assay, coding_catalog, digest, load_design, metrics,
                                   REPO, RNA, TRANSFER)
from scripts.systems_transfer_issue import aligned
from vhcell.systems_field import build_field, losses

TRANSFER_PINS = {'600':TRANSFER,
                 '604':{"Kiselev":"56814578bceb830a550c99d83c4c4a3249450ea158c02803208ddc0e3573b8ff","Weizmann":"49675742d30e2aa20f9c002258c1df15b6eb91ee418b6a757074b380180479d5"},
                 '605':{"Kiselev":"e1e5bfcc8075e48da0caaf5d6d48ef940b4fc25bc4800e2d8c5216e493fa7047","Weizmann":"2fbfa4923eddd29d87caa442ff24a423affda7decfe18152293da689552853f1"}}
NOMINEES = ['noise_eb','modules']


def assert_split(receipt, receiver, design):
    held = sorted(s for s,item in design.items() if item['lab']==receiver)
    train = sorted(set(design)-set(held))
    if (not train or not held or receipt['receiver']!=receiver or sorted(receipt['sources'])!=train
            or sorted(receipt['held'])!=held or sorted(receipt['outputs'])!=held):
        raise ValueError('Incorrect receiving group or training inputs')


def combine(parts):
    genes,times = parts[0]['genes'],parts[0]['minutes']
    labels,blocks = [],[]
    for packet in parts:
        names = list(map(str,packet['names']))
        v = packet['predictions']
        if (not np.array_equal(packet['genes'],genes) or not np.array_equal(packet['minutes'],times)
                or v.shape!=(len(names),len(genes),len(times)) or not np.isfinite(v).all()):
            raise ValueError('Misaligned or invalid forecast')
        labels.extend(names)
        blocks.append(v)
    if len(set(labels))!=len(labels) or len(set(genes))!=len(genes):
        raise ValueError('Duplicate identities')
    return genes,times,labels,np.concatenate(blocks)


def duplicates(labels,values):
    groups = {}
    for name,value in zip(labels,values,strict=True):
        groups.setdefault(sha256(value.tobytes()).digest(),[]).append(name)
    return [names for names in groups.values() if len(names)>1]


def issued(path,pin,lab,key,design,hashes):
    if digest(path/'issued.json')!=pin:
        raise ValueError('Unrecognized release')
    record = json.loads((path/'issued.json').read_bytes())
    assert_split(record,lab,design)
    assert record['input']==RNA and record['design']==hashes['design.json']
    assert all(digest(REPO/k)==v for k,v in record['code'].items())
    file = path/(key+'.npz')
    if digest(file)!=record['outputs'][key]:
        raise ValueError('Forecast checksum mismatch')
    with np.load(file) as f:
        np.testing.assert_array_equal(f['names'],record['models'])
        return dict(f)


def direct(path,key,genes,times):
    folder = path/'issued'
    if digest(folder/'issued.json')!=PINS[key]:
        raise ValueError('Direct model checksum mismatch')
    info = json.loads((folder/'issued.json').read_bytes())
    assert digest(folder/'full.npz')==info['files']['full.npz']
    with np.load(folder/'full.npz') as f:
        positions = [list(f['minutes']).index(t) for t in times]
        _,_,pred = aligned(f['genes'],times,f['rna'][positions].T,genes)
    return dict(names=[key+'.full'],predictions=pred[None],genes=genes,minutes=times)


def score(folders, pins, nominees, seed):
    design,hashes = load_design(folders['596'],RNA)
    catalog = coding_catalog(folders['594'])
    report = dict(issued=pins,direct={k:PINS[k] for k in ('601','603')},assay=RNA,
                  seed=seed,metrics={},duplicates={},comparisons={},losses={},chromosomes={})
    panels = {}
    for key,entry in design.items():
        lab = entry['lab']
        parts = [issued(folders[k]/lab,v[lab],lab,key,design,hashes) for k,v in pins.items()]
        for k in ('601','603'):
            parts.append(direct(folders[k],k,parts[0]['genes'],parts[0]['minutes']))
        genes,times,labels,values = combine(parts)
        assert len(genes)==5618 and all(g in catalog for g in genes)
        assert report.setdefault('models',labels)==labels
        symbols,minutes,observed = assay(folders['596'],key,entry,hashes)
        np.testing.assert_array_equal(times,minutes)
        _,_,y = aligned(symbols,minutes,observed,genes)
        trial = y,values,np.array([chromosome(catalog[g]) for g in genes])
        panels[key] = trial
        report['duplicates'][key] = duplicates(labels,values)
        report['metrics'][key] = metrics(trial,labels,times)
    for subset,targets in (('',nominees),('_curves',['modules'])):
        selected = [s for s in labels if not subset or not s.startswith('noise_')]
        ids = [labels.index(s) for s in selected]
        names,spec = build_field(selected)
        for group,keys in {'Kiselev':['GSE69822'],'GSE33538':['GSE33538'],'GSE53405':['GSE53405'],
                           'Weizmann':['GSE33538','GSE53405']}.items():
            label = group+subset
            roster = sorted(set.union(*(set(panels[k][2][np.isfinite(panels[k][0]).any(1)]) for k in keys)))
            report['chromosomes'][label] = roster
            components = []
            for key in keys:
                y,p,c = panels[key]
                components.append(losses(y,p[ids],c,roster,spec))
            report['losses'][label] = [dict(series=k,counts=n.tolist(),sums=t.tolist())
                                       for k,(t,n) in zip(keys,components,strict=True)]
            print(label,len(names),flush=True)
            report['comparisons'][label] = summarize(components,names,spec,targets,seed)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ('594','596','600','601','603','604','605','607')
    for key in keys:
        parser.add_argument('d'+key,type=Path)
    args = vars(parser.parse_args())
    folders = {k:args['d'+k] for k in keys}
    if digest(REPO/'docs/repeat_systems_transfer_field_plan.md')!='430e0bb408284fcebae5d72da82774a4a93d6fa9aa52a47226ebf8c5b94eadd3':
        raise ValueError('Protocol mismatch')
    write_report(folders['607'],score(folders,TRANSFER_PINS,NOMINEES,607))
