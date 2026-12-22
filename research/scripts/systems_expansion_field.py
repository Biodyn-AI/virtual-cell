"""Compare measurement and cell population models, including all earlier transfer methods."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_observation_field import GROUPS, prepare, roster
from scripts.systems_transfer_field import (REPO, TRANSFER_PINS, build_field, digest, duplicates,
    losses, metrics, summarize, write_report)

COPIES = {'sensor_no_counts':'observer','instrument_no_counts':'instrument'}


def check_duplicates(labels,values):
    for copy,original in COPIES.items():
        if not np.array_equal(values[labels.index(copy)],values[labels.index(original)]):
            raise ValueError(f'Counting ablation unexpectedly changes {original}')


def subset(labels,families,scope,active):
    eligible = {'pool':set(labels),'matched':set(labels)-set(families['612']),
                'family':set(families['616'])}[scope]
    return [k for k in labels if k in eligible and not (active and k in COPIES)]


def project(names,components,selection):
    """Reuse the absolute losses of surviving pairs with their original mixing order."""
    positions = {key:i for i,key in enumerate(names)}
    titles,spec = build_field(selection)
    ids = [positions[k] for k in titles]
    return titles,spec,[(values[:,ids],counts) for values,counts in components]


def assess(out,pins,trials,families,labels,design):
    overview = dict(issued=pins,models=labels,families=families,metrics={},duplicates={},
                    files={},summary={})
    out.mkdir()
    for key,trial in trials.items():
        overview['metrics'][key] = metrics(trial,labels,design[key]['minutes'])
        overview['duplicates'][key] = duplicates(labels,trial[1])
    check_duplicates(labels,trials['GSE69822'][1])
    names,spec = build_field(labels)
    for group,keys in GROUPS.items():
        chromosomes = roster(trials,keys)
        all_losses = [losses(*trials[k],chromosomes,spec) for k in keys]
        for scope in ('pool','matched','family'):
            for active in ([False,True] if group=='Kiselev' else [False]):
                tag = group+'_'+scope+('_active' if active else '')
                methods = subset(labels,families,scope,active)
                titles,parts,components = project(names,all_losses,methods)
                print(tag,len(titles),flush=True)
                rows = summarize(components,titles,parts,['instrument'],611)
                report = dict(comparisons=rows,models=methods,chromosomes=chromosomes,seed=611,
                              losses=[dict(series=k,counts=n.tolist(),sums=t.tolist())
                                      for k,(t,n) in zip(keys,components,strict=True)])
                path = out/tag
                path.mkdir()
                write_report(path,report)
                overview['files'][tag] = digest(path/'comparisons.json.gz')
                overview['summary'][tag] = [r for r in rows if r['comparison'] in
                    ('field','own_pairs','zero','observer','instrument_local','instrument_identity',
                     'instrument_single','instrument_common','instrument_tangent','instrument_log')]
                del report,rows
    write_report(out,overview)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('specification',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if digest(REPO/'docs/repeat_systems_expansion_field_plan.md')!='d764910e69e0b5a1550cf0e1227410d4f471495749c13e197674511b4463a14a':
        raise ValueError('Protocol mismatch')
    run = json.loads(args.specification.read_bytes())
    folders = {k:Path(v) for k,v in run['folders'].items()}
    if set(run['additional'])!={'608','611','612','616'}:
        raise ValueError('Incomplete competitor field')
    pins = {**TRANSFER_PINS,**run['additional']}
    assess(args.output,pins,*prepare(folders,pins))
