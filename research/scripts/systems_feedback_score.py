"""Paired scoring of the frozen direct EGF simulations on all predesignated panels."""
import argparse
import gzip
import json
from pathlib import Path
import re

import numpy as np

from scripts.systems_score import (assay, coding_catalog, digest, ISSUE, load_design,
                                   metrics, panel, PROTEIN, RNA, REPO)
from vhcell.systems_field import build_field, evaluate, losses

PINS = {'594':ISSUE, '601':'2df770f3efa7bbd663e5a5f8f2505994778244fa6400d16185022e2c53ce24ad',
        '603':'a1604c8d680ccc1961ba278dbcfe581a95a7473d489042be6eea2ccd6324a3aa'}
LATE = '6293d635545c1f9db2ce92703e622496f8cffa1b5059b6fd178fa575437b21bd'
NOMINEES = ['601.full','603.full']


def chromosome(name):
    """Collapse cytoband text and alternate loci to the chromosome, without dropping genes."""
    if name in ('mitochondria','not on reference assembly'):
        return 'MT' if name=='mitochondria' else 'unplaced'
    match = re.fullmatch(r'([1-9]|1[0-9]|2[0-2]|X|Y)(?:cen.*| .*)?',name)
    if not match:
        raise ValueError(f'Unrecognized chromosome {name}')
    return match.group(1)


def match_at_day(*assays):
    paired = []
    for genes,times,y in assays:
        slot, = np.flatnonzero(times==1440)
        if len(set(genes))!=len(genes):
            raise ValueError('Ambiguous symbol')
        paired.append({g:v for g,v in zip(genes,y[:,slot],strict=True) if np.isfinite(v)})
    names = np.array(sorted(set.intersection(*(set(d) for d in paired))))
    return [(names,np.array([1440]),np.array([[d[g]] for g in names])) for d in paired]


def benchmarks(names):
    return [s for s in names if s.split('.')[-1] not in ('standard','half_step','tiny8','tiny12')]


def bank(folders, pins):
    stored = {}
    for family,pin in pins.items():
        path = folders[family]/'issued'
        if digest(path/'issued.json')!=pin:
            raise ValueError('Model has changed')
        inventory = json.loads((path/'issued.json').read_bytes())
        for mode in inventory['modes']:
            f = path/(mode+'.npz')
            if digest(f)!=inventory['files'][f.name]:
                raise ValueError('Forecast has changed')
            with np.load(f) as packet:
                if not stored:
                    symbols,minutes = packet['genes'],packet['minutes']
                np.testing.assert_array_equal(packet['genes'],symbols)
                np.testing.assert_array_equal(packet['minutes'],minutes)
                est = {key:packet[key] for key in ('rna','protein')}
                if mode=='zero':
                    if any(np.any(v!=0) for v in est.values()):
                        raise ArithmeticError('Nonzero zero control')
                    stored['zero'] = est
                else:
                    stored[family+'.'+mode] = est
    return symbols,{int(t):i for i,t in enumerate(minutes)},stored


def summarize(components,names,spec,nominees,seed):
    totals,counts = (np.stack(group) for group in zip(*components,strict=True))
    rows = evaluate(totals,counts,names,spec,nominees,16384,seed)
    repeat = [r['model'] for r in rows if r['comparison']=='field' and r['gain']>0]
    if repeat:
        rows.extend(evaluate(totals,counts,names,spec,repeat,65536,seed))
    for row in rows:
        if row['comparison'] in ('field','zero'):
            print(row['model'],row['comparison'],row['winner'],
                  *(round(row[k],5) for k in ('gain_pct','lower_pct_97_5','upper_pct_97_5')),flush=True)
    return rows


def score(folders,pins,nominees,seed):
    catalog = {g:chromosome(name) for g,name in coding_catalog(folders['594']).items()}
    modeled,lookup,stored = bank(folders,pins)
    labels = benchmarks(stored)
    ids = [list(stored).index(name) for name in labels]
    names,spec = build_field(labels)
    observed = {}
    assay_pins = {'596':RNA,'597':PROTEIN,'602':LATE}
    for key,pin in assay_pins.items():
        design,hashes = load_design(folders[key],pin)
        if key=='597':
            design = {'protein':design}
        for series,entry in design.items():
            observed[series] = assay(folders[key],series,entry,hashes)
    observed['matched_rna'],observed['matched_protein'] = match_at_day(
        observed['GSE282654'], observed['protein'])
    report = dict(issued=pins,assays=assay_pins,nominees=nominees,seed=seed,models=labels,
                  metrics={},comparisons={},coverage={},losses={})
    rosters = {}
    groups = {'Weizmann':['GSE33538','GSE53405'],'OHSU':['GSE152409','GSE282654']}
    for extend in (False,True):
        suffix = '_coding' if extend else '_modeled'
        panels = {}
        for series,(genes,times,y) in observed.items():
            kind = 'protein' if series.endswith('protein') else 'rna'
            curves = np.stack([d[kind][[lookup[t] for t in times]].T for d in stored.values()])
            trial = panel(genes,y,catalog,modeled,curves,extend)
            label = series+suffix
            report['metrics'][label] = metrics(trial,list(stored),times)
            measured = np.isfinite(trial[0])
            report['coverage'][label] = dict(assigned=len(measured),measured=int(measured.any(1).sum()),
                                              observations=int(measured.sum()),minutes=times.tolist())
            panels[series] = trial
        for key,series in {**{k:[k] for k in panels},**groups}.items():
            label = key+suffix
            print(label,flush=True)
            roster = sorted(set.union(*(set(panels[k][2][np.isfinite(panels[k][0]).any(1)]) for k in series)))
            rosters[label] = roster
            components = []
            for item in series:
                y,p,c = panels[item]
                components.append(losses(y,p[ids],c,roster,spec))
            report['losses'][label] = [dict(series=k,counts=n.tolist(),sums=t.tolist())
                                       for k,(t,n) in zip(series,components,strict=True)]
            report['comparisons'][label] = summarize(components,names,spec,nominees,seed)
    report['chromosomes'] = rosters
    return report


def write_report(folder,report):
    path = folder/'comparisons.json.gz'
    with path.open('xb') as f, gzip.GzipFile(fileobj=f,mode='wb',mtime=0,compresslevel=5) as z:
        z.write(json.dumps(report,separators=(',',':'),allow_nan=False).encode())
    print('Saved',digest(path),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    keys = ('594','596','597','601','602','603')
    for key in keys:
        parser.add_argument('d'+key,type=Path)
    args = vars(parser.parse_args())
    folders = {k:args['d'+k] for k in keys}
    if digest(REPO/'docs/repeat_systems_feedback_plan.md')!='91b2e239700ab3db5c0515a9aa25a63e23df5cc7bd42f7248bc49b446772e327':
        raise ValueError('Protocol mismatch')
    write_report(folders['603'],score(folders,PINS,NOMINEES,603))
