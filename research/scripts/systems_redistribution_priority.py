"""Study 825. Signed retrieval on frozen primary RNA forecasts without model fitting."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from scripts import systems_redistribution_external_assessment as conditional
from scripts import systems_redistribution_transfer_assessment as control
from scripts.systems_redistribution_blind_inputs import preflight
from scripts.systems_serum_reader import BASE, receipt, require
from scripts.systems_serum_test import normal_pressure, sha, write
from vhcell import systems_redistribution_priority as ranking

ROOT = BASE/'2026-12-18-systems-redistribution-priority'
ASSESSMENTS = {'conditional':'503a00257b56501452e5a414b4866ff268b86374cca93f35386e1852c23286fd',
               'control':'dd3735effdc166800dd7b531af28ac7682be068257cd975b3b2f6540ac1abf50'}


def competition(kind):
    require(kind in ASSESSMENTS,'Unknown task')
    protocol,baseline = (conditional,'conventional') if kind=='conditional' else (control,'matched')
    labels,spec,registered = protocol.field()
    groups = {}
    for model,fields in registered.items():
        groups[model] = dict(unrestricted=fields['unrestricted'],field=fields['field'],
                             individuals=fields['singles'],baseline=fields[baseline],
                             measurement=np.array([len(labels)]),null=np.array([labels.index('688.zero')]))
    return labels,spec,groups


def score(y,ref,p,chrom,field,path,size=16384):
    labels,spec,groups = field
    order,n,counts = ranking.panel(y,ref,p,chrom,spec)
    names = [*labels,'measurement']
    rng = np.random.default_rng(825)
    draws = rng.multinomial(len(n),np.full(len(n),1./len(n)),size=size).astype(float)
    means = counts.mean(0)
    ranks = ranking.ranks(means[:,:-1].sum(0))
    with path.open('xb') as f:
        np.savez_compressed(f,chromosome=order,quota=n,overlap=counts,rank=ranks)
    with np.load(path) as check:
        np.testing.assert_array_equal(check['overlap'],counts)
    rows = {}
    for nominee,sets in groups.items():
        idx = names.index(nominee)
        comparisons = {name:ranking.comparison(means,n,draws,names,idx,ids) for name,ids in sets.items()}
        rows[nominee] = dict(rank=int(ranks[idx]),by_index_pct=(100.*counts[:,:,idx].sum(1)/n.sum()).tolist(),
                             comparisons=comparisons)
    return dict(n=len(y),rotations=y.shape[1],places=int(n.sum()),draws=size,chromosome=order.tolist(),
                field=len(labels),reference_pct=100.*means[:,-1].sum()/n.sum(),rows=rows,sha=sha(path))


def assemble(kind,task,registry,join):
    """Reuse the original receipt checks. Neither field is retrained for this endpoint."""
    require(task in conditional.SITES and kind in ASSESSMENTS,'Unknown task')
    signature = receipt(conditional.FORECAST/task/'predictions'/'issued.json',join)
    require(signature['acquisition']==registry[task]['acquisition'] and signature['experiment']==task,
            'Target pair changed')
    if kind=='conditional':
        source,_,observed,_ = conditional.load(task,registry[task]['acquisition'],join,ASSESSMENTS[kind])
        for site in conditional.SITES[task]:
            with np.load(source/(site+'_primary')/'forecasts.npz') as saved:
                yield site,dict(saved),observed[site]
    else:
        locks = control.locked(ASSESSMENTS[kind])
        records,extras,observed,atlas = control.prepare(task,registry,locks)
        for site in conditional.SITES[task]:
            key = site+'_primary'
            prior = control.blind.join_bank(*control.blind.forecasts(task,key,records),atlas)
            yield site,control.extend(prior,*control.read_extra(extras,key)),observed[site]


def execute(kind,task,path,pin,join,lock):
    preflight(ROOT,lock)
    registry = receipt(Path(path),pin)
    control.base_registry(registry)
    field = competition(kind)
    home = ROOT/task/kind
    home.mkdir(parents=True)
    records = {}
    for site,packet,raw in assemble(kind,task,registry,join):
        normal_pressure()
        y,ref = conditional.targets(raw,packet['groups'],.1)
        p = packet['predictions']
        require(not p[field[0].index('688.zero')].any(),'Null changed')
        start = time.monotonic()
        records[site] = score(y,ref,p,packet['chromosome'],field,home/(site+'.npz'))
        print('Saved',site,round(time.monotonic()-start,1),flush=True)
    require(set(records)==set(conditional.SITES[task]),'Incomplete comparison')
    preflight(ROOT,lock)
    return write(home/'ranking.json',dict(study=825,task=task,kind=kind,lock=lock,
                 assessment=ASSESSMENTS[kind],registry=pin,forecast=join,panels=records))


def rehearse():
    normal_pressure()
    rng = np.random.default_rng(693)
    for kind,r in [('conditional',2),('control',3)]:
        names,spec,groups = field = competition(kind)
        n = 440
        chrom = np.arange(n)%20
        y = rng.normal(size=(n,r))
        p = rng.normal(size=(196 if kind=='conditional' else 179,n,r))
        p[names.index('688.zero')] = 0.
        p[names.index(next(iter(groups)))] = y
        start = time.monotonic()
        row = score(y,-y,p,chrom,field,ROOT/(kind+'_synthetic.npz'),size=64)
        require(row['rows'][next(iter(groups))]['rank']==1 and row['reference_pct']==0.,
                'Artificial ordering failed')
        print('Synthetic',kind,n,r,len(spec),round(time.monotonic()-start,2),flush=True)
    # Time the full quartile field over one large, entirely manufactured chromosome.
    x = rng.normal(size=(len(control.METHODS),1200))
    start = time.monotonic()
    hits = ranking.matches(x[0],x,np.asarray(spec))
    require(hits[0]==60.,'Incorrect simulation')
    print('Timing',len(hits),x.shape[1],round(time.monotonic()-start,2),flush=True)
    from scripts.systems_redistribution_blind_model import dependencies
    print(json.dumps(dependencies()))


if __name__=='__main__':
    if sys.argv[1:]==['rehearse']:
        rehearse()
    else:
        print(execute(*sys.argv[1:]),flush=True)
