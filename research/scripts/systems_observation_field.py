"""Evaluate RNA interventions under both matched and expanded reference information."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_transfer_field import (REPO, RNA, TRANSFER_PINS, aligned, assay, build_field,
    chromosome, coding_catalog, combine, digest, direct, duplicates, issued, load_design,
    losses, metrics, summarize, write_report)

ANCHOR = dict(series='GSE14987',lab='Wolfer',egf_ng_ml=50,minute=120,
              sha256='6e4309e277ad4cdc1df4c8854eecf4dbadd98376969f338e31fc249ca9fc1ec3')
GROUPS = {'Kiselev':['GSE69822'],'GSE33538':['GSE33538'],'GSE53405':['GSE53405'],
          'Weizmann':['GSE33538','GSE53405']}


def panels(family):
    if family=='pool':
        return ['main','active']
    return ['main','matched','active'] if family=='611' else ['main','matched']


def verify_auxiliary(receipt):
    if any(receipt['auxiliary'].get(k)!=v for k,v in ANCHOR.items()):
        raise ValueError('Different auxiliary input')


def select(names,families,focus,subset,receiver):
    """Apply prespecified family exclusions before computing pairwise forecasts."""
    if subset not in panels(focus):
        raise ValueError('Unknown field')
    if subset=='matched':
        include = set(families[focus])
    else:
        include = set(names)
        for key in ('611','612'):
            if focus not in ('pool',key):
                include.difference_update(families.get(key,[]))
    if subset=='active' and receiver=='Kiselev':
        include.remove('sensor_no_counts')
    return [i for i,name in enumerate(names) if name in include]


def roster(trials,keys):
    return sorted(set.union(*(set(trials[k][2][np.isfinite(trials[k][0]).any(1)]) for k in keys)))


def prepare(folders,pins):
    design,hashes = load_design(folders['596'],RNA)
    catalog = coding_catalog(folders['594'])
    trials,families = {},{}
    labels = None
    for key,entry in design.items():
        lab = entry['lab']
        parts = []
        for family,stamps in pins.items():
            source = folders[family]/lab
            packet = issued(source,stamps[lab],lab,key,design,hashes)
            bank = packet['names'].tolist()
            if families.setdefault(family,bank)!=bank:
                raise ValueError('Altered model roster')
            if family=='612':
                verify_auxiliary(json.loads((source/'issued.json').read_bytes()))
            parts.append(packet)
        for k in ('601','603'):
            parts.append(direct(folders[k],k,parts[0]['genes'],parts[0]['minutes']))
        genes,times,names,values = combine(parts)
        if labels is None:
            labels = names
        if names!=labels or len(genes)!=5618 or any(g not in catalog for g in genes):
            raise ValueError('Unexpected assay panel')
        symbols,minutes,observed = assay(folders['596'],key,entry,hashes)
        np.testing.assert_array_equal(times,minutes)
        _,_,truth = aligned(symbols,minutes,observed,genes)
        if families.get('611') and lab=='Kiselev':
            np.testing.assert_array_equal(values[labels.index('sensor_no_counts')],
                                          values[labels.index('observer')])
        trials[key] = truth,values,np.array([chromosome(catalog[g]) for g in genes])
    return trials,families,labels,design


def assess(out,focus,pins,nominees,trials,families,labels,design):
    overview = dict(focus=focus,issued=pins,models=labels,families=families,nominees=nominees,
                    metrics={},duplicates={},files={},summary={})
    out.mkdir()
    for key,trial in trials.items():
        overview['metrics'][key] = metrics(trial,labels,design[key]['minutes'])
        overview['duplicates'][key] = duplicates(labels,trial[1])
    for subset in panels(focus):
        for group,keys in GROUPS.items():
            if subset=='active' and group!='Kiselev':
                continue
            tag = group+'_'+subset
            ids = select(labels,families,focus,subset,group)
            methods = [labels[i] for i in ids]
            names,spec = build_field(methods)
            chromosomes = roster(trials,keys)
            components = []
            for key in keys:
                y,p,c = trials[key]
                components.append(losses(y,p[ids],c,chromosomes,spec))
            print(tag,len(names),flush=True)
            rows = summarize(components,names,spec,nominees,611)
            report = dict(comparisons=rows,models=methods,chromosomes=chromosomes,seed=611,
                          losses=[dict(series=k,counts=n.tolist(),sums=t.tolist())
                                  for k,(t,n) in zip(keys,components,strict=True)])
            path = out/tag
            path.mkdir()
            write_report(path,report)
            overview['files'][tag] = digest(path/'comparisons.json.gz')
            overview['summary'][tag] = [r for r in rows if r['comparison'] in ('field','own_pairs','zero')]
            del report,rows
    write_report(out,overview)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('specification',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if digest(REPO/'docs/repeat_systems_observation_field_plan.md')!='34ba077acd9003ce0f4b0548743bdd5785599c49ec0206225fd7d140ba7220cf':
        raise ValueError('Protocol mismatch')
    run = json.loads(args.specification.read_bytes())
    folders = {k:Path(v) for k,v in run['folders'].items()}
    pins = {**TRANSFER_PINS,**run['additional']}
    assess(args.output,run['focus'],pins,run['nominees'],*prepare(folders,pins))
