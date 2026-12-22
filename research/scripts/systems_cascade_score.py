"""Evaluate RNA processing and shared response on two familiar programs and Manchester."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.systems_cascade_issue import EXTERNAL, split
from scripts.systems_observation_field import GROUPS, prepare, roster, verify_auxiliary
from scripts.systems_transfer_field import (REPO, TRANSFER_PINS, build_field, chromosome,
    coding_catalog, combine, digest, duplicates, losses, metrics, summarize, write_report)

CASCADE = {
    "Kiselev": "08fce54fb3e071cdc4ec3c9eded6b06f950e6c07e45bf91d3af20e9664527ce9",
    "Weizmann": "be684e37c8f0b6b4b50a0745264ad52f9504d6a7d4cdea9e45bc98eb74609c86",
    "Manchester": "07be901ad32c26c83f14915e4659f7fd846302743f6b864daa2aa0650c941e52"
}
MEASUREMENT = 'ba3f5b95410007dbb175b430dfc5f550a739b457026cd2ce58946fed201cb247'
VIEWS = ('y','y_finite','y_counts','y_nt1','y_nt2','y_unscaled')


def external_roles(record):
    train,held = split('Manchester')
    if (record['receiver']!='Manchester' or sorted(record['sources'])!=train
            or record['held']!=held or sorted(record['outputs'])!=held):
        raise ValueError('Manchester split mismatch')


def reference_panel(ref,genes,view,n):
    values = ref[view]
    mask = np.isfinite(values)
    if (not np.array_equal(ref['genes'],genes) or not np.array_equal(ref['minutes'],[30,90,180])
            or values.shape!=(len(genes),3) or np.any(np.isinf(values))
            or mask.all(1).sum()!=n or np.any(mask.any(1)!=mask.all(1))):
        raise ValueError('External assay registration mismatch')
    return values


def groups(scope):
    if scope=='original':
        return GROUPS
    if scope=='external':
        return {'Manchester'+view[1:]:[view] for view in VIEWS}
    raise ValueError('Unknown scope')


def verify_issues(root):
    for lab,pin in CASCADE.items():
        path = root/lab/'issued.json'
        if digest(path)!=pin:
            raise ValueError('Expected all three 621 receipts before any scoring')
        meta = json.loads(path.read_bytes())
        train,held = split(lab)
        if (meta['sources']!=train or meta['held']!=held or sorted(meta['outputs'])!=held
                or meta['receiver']!=lab or meta['nominee']!='cascade'):
            raise ValueError('Cascade split')
        verify_auxiliary(meta)
        for k in held:
            if digest(path.parent/(k+'.npz'))!=meta['outputs'][k]:
                raise ValueError('Changed cascade predictions')


def external_packet(root,pin,number):
    directory = root/'Manchester'
    receipt = directory/'issued.json'
    if digest(receipt)!=pin:
        raise ValueError('Changed issue')
    meta = json.loads(receipt.read_bytes())
    external_roles(meta)
    path = directory/(EXTERNAL+'.npz')
    if digest(path)!=meta['outputs'][EXTERNAL] or any(digest(REPO/k)!=v for k,v in meta['code'].items()):
        raise ValueError('Corrupt reference forecasts or implementation')
    with np.load(path) as f:
        packet = dict(f)
    if len(packet['names'])!=number or list(packet['names'])!=meta['models']:
        raise ValueError('Changed control labels')
    return packet


def manchester(folders,pin):
    cascade = external_packet(folders['621'],CASCADE['Manchester'],24)
    controls = external_packet(folders['623'],pin,48)
    if any(not name.startswith('ref_') for name in controls['names']):
        raise ValueError('Unregistered control')
    genes,times,labels,pred = combine([cascade,controls])
    catalog = coding_catalog(folders['594'])
    if len(genes)!=5618 or list(times)!=[30,90,180]:
        raise ValueError('External time or roster')
    c = np.array([chromosome(catalog[g]) for g in genes])
    path = folders['620']/'score_only'/(EXTERNAL+'.npz')
    if digest(path)!=MEASUREMENT:
        raise ValueError('Different historical measurement')
    with np.load(path) as ref:
        trials = {v:(reference_panel(ref,genes,v,4308 if v=='y_finite' else 3810),pred,c)
                  for v in VIEWS}
    return trials,{'621':cascade['names'].tolist(),'623':controls['names'].tolist()},labels,{
        v:{'minutes':times.tolist()} for v in VIEWS}


def summarize_set(trials,labels,chromosomes,chosen):
    positions = [labels.index(k) for k in chosen]
    titles,spec = build_field(chosen)
    entries = [losses(y,p[positions],c,chromosomes,spec) for y,p,c in trials]
    rows = summarize(entries,titles,spec,['cascade'],611)
    return dict(models=chosen,chromosomes=chromosomes,seed=611,comparisons=rows,
                losses=[dict(counts=n.tolist(),sums=v.tolist()) for v,n in entries])


def assess(out,scope,pins,trials,families,labels,design):
    out.mkdir()
    overview = dict(scope=scope,pins=pins,models=labels,families=families,summary={},files={},
                    metrics={},duplicates={})
    for key,trial in trials.items():
        overview['metrics'][key] = metrics(trial,labels,design[key]['minutes'])
        overview['duplicates'][key] = duplicates(labels,trial[1])
    for name,keys in groups(scope).items():
        c = roster(trials,keys)
        panels = {'all':labels}
        if scope=='original' or name=='Manchester':
            panels['same'] = families['621']
        for field,methods in panels.items():
            tag = name+'_'+field
            print(tag,len(methods),flush=True)
            report = summarize_set([trials[k] for k in keys],labels,c,methods)
            report['series'] = keys
            folder = out/tag
            folder.mkdir()
            write_report(folder,report)
            overview['files'][tag] = digest(folder/'comparisons.json.gz')
            overview['summary'][tag] = [r for r in report['comparisons']
                if r['comparison'] in methods or r['comparison'] in ('field','own_pairs')]
            del report
    write_report(out,overview)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    if digest(REPO/'docs/repeat_systems_cascade_test_plan.md')!='7d505ec5b84a0a636a6fd2309ef233d8749c6bd4bdbfecc786952bce83671597':
        raise ValueError('Assessment plan changed')
    spec = json.loads(args.spec.read_bytes())
    folders = {k:Path(v) for k,v in spec['folders'].items()}
    verify_issues(folders['621'])
    if spec['scope']=='original':
        if set(spec['additional'])!={'608','611','612','616'}:
            raise ValueError('Missing prior rivals')
        pins = {**TRANSFER_PINS,**spec['additional'],'621':CASCADE}
        inputs = prepare(folders,pins)
    elif spec['scope']=='external':
        pins = {'621':CASCADE,'623':spec['controls'],'620':MEASUREMENT}
        inputs = manchester(folders,pins['623'])
    else:
        raise ValueError('Unknown receiver')
    assess(args.output,spec['scope'],pins,*inputs)
