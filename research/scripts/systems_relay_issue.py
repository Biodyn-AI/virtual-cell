"""Apply a fixed external time course to the coupled coding-axis model."""
import json
from pathlib import Path
import sys
import time

import numpy as np

from scripts.systems_site_cell_issue import (
    BANK, CLOCKS, Circuit, GROSS, REPO, STAMPS as BASE_STAMPS, assemble, configure, counts,
    degrees, digest, inventory, prepare_clock, rates, read, resources, sites)
from vhcell.systems_relay import MODES, project, propagate, sample

PLAN = '480b5a4e8d57be4a44b017ff39bfa66270db61a4d9fe4cf3844cf1dcd837b63d'
CATALYST = 'ff5bd95c94fa2a9d72d1276ad28017ca7ad56227c65f563283dcc2b80dd2268b'
COUPLED = '593bd070a44a0cc7573cb3906ce7d70ed7fe667ac09e980b76a15e966f46aa38'
STAMPS = (*BASE_STAMPS,'scripts/systems_relay_issue.py','src/vhcell/systems_relay.py')


def compare(y,ref):
    if set(ref)-{'genes','nodes','minutes','partners','forced'}!=set(y):
        raise ValueError('Missing parent output')
    gap = max(float(abs(ref[k]-v).max()) for k,v in y.items())
    if not gap<=1.e-10:
        raise ArithmeticError('Unexplained difference from coupled cell')
    return gap


def verify_axis(graph,observations,latent,times):
    for k in ('accession','residue','position','substrate_gene'):
        np.testing.assert_array_equal(graph[k],observations[k])
    np.testing.assert_array_equal(graph['nodes'],latent['nodes'])
    if latent['minutes'][-1]!=15 or not np.isin(latent['minutes'],times).all():
        raise ValueError('Missing observation time')


def issue(dest,catalyst,coupled,native,table,*paths):
    roots = dict(zip(BANK,paths,strict=True))
    target = dest/'issued'
    sources = [roots[k]/'issued'/name for k,(_, *names) in BANK.items()
               for name in ('issued.json',*names)]
    outputs = [target/(k+'.npz') for k in MODES]
    additional = [catalyst/'issued'/k for k in ('issued.json','Feng.npz','latent.npz')]
    replay = [coupled/'issued'/k for k in ('issued.json','coupled.npz')]
    sys.addaudithook(sites.audit([*sources,native/'tight.npz',native/'issued.json',table,
                                  *additional,*replay,*outputs,target/'issued.json']))
    if digest(REPO/'docs/repeat_systems_relay_plan.md')!=PLAN:
        raise ValueError('Changed plan')
    note = dict(plan=PLAN,study=677,nominee='relay',inputs={k:v[0] for k,v in BANK.items()},
                native=GROSS,complexes=rates.INPUTS['complexes.json'],minutes=CLOCKS,
                catalyst=CATALYST,coupled=COUPLED,
                code={k:digest(REPO/k) for k in STAMPS},modes={},files={})
    meta,layers,chrom,clocks,turnover,driver,links,graph,classes,signal,forced = read(roots,native,table)
    files = inventory(catalyst/'issued',CATALYST,['latent.npz','Feng.npz'])
    reference = inventory(coupled/'issued',COUPLED,['coupled.npz'])['coupled.npz']
    with np.load(files['latent.npz']) as h, np.load(files['Feng.npz']) as observed:
        verify_axis(graph,observed,h,driver[:,0])
        times = h['minutes']
        receivers,curves,first = project(graph,forced,observed['source_support'],h['activity'],h['site'])
    note['relay'] = dict(enzyme=first,site=len(receivers)-first,unique=len(np.unique(receivers)),
                         recipients=receivers.tolist(),times=times.tolist())
    ids = np.flatnonzero(links.getnnz(1)>0)
    target.mkdir()
    for mode,path in zip(MODES,outputs,strict=True):
        resources()
        start = time.monotonic()
        print('Running',mode,flush=True)
        kind = mode if mode in ('no_stability','no_chromatin') else 'full'
        adjusted,_,switch,_ = configure(meta,chrom,clocks,kind)
        adjusted['protein_half_min'] = prepare_clock(meta['protein_half_min'],turnover,mode)
        net = assemble(adjusted,layers,'full')
        np.testing.assert_array_equal(net.nodes,graph['nodes'])
        circuit = Circuit(graph,classes,signal,forced,'no_feedback' if mode=='no_feedback' else 'balance')
        model = net,switch,circuit,graph['substrate_gene'],links
        size = degrees(*model)
        if mode=='relay':
            note['coordinates'] = dict(total=size,forced=len(forced),coding=len(net.genes),
                 activities=circuit.n,sites=circuit.m,complexes=len(ids),edges=int(links.nnz),
                 shortcuts_removed=circuit.removed,feedback_sites=int(circuit.feedback.nnz))
        if note['coordinates']['total']!=size:
            raise ValueError('Inconsistent dimensions')
        extra = sample(times,curves,driver[:,0],{'fast':5.,'slow':120.}.get(mode,30.))
        y = propagate(model,driver,np.array(CLOCKS),receivers,extra,first,mode)
        if mode=='replay':
            with np.load(reference) as ref:
                for k,v in dict(genes=net.genes,nodes=net.nodes,minutes=CLOCKS,partners=ids,forced=forced).items():
                    np.testing.assert_array_equal(ref[k],v)
                note['replay_gap'] = compare(y,ref)
        if mode=='relay':
            full = y
        gap = {k:float(abs(v-full[k]).max()) for k,v in y.items()}
        mass = float(abs(y['free']+.75*np.exp2(y['engaged'])@net.w-1).max())
        if mass>1.e-11:
            raise ArithmeticError('Free ribosome imbalance')
        if mode=='zero' and (counts(y,[],1.e-11)['changed'] or abs(y['free']-.25).max()>1.e-11):
            raise ArithmeticError('Unforced equilibrium drift')
        if mode=='half_step' and max(gap.values())>.002:
            raise ArithmeticError('Discretization '+str(gap))
        note['modes'][mode] = dict(difference=gap,mass=mass,
            movement={str(t):counts(y,forced,t) for t in (.001,.01)},
            ranges={k:[float(v.min()),float(v.max())] for k,v in y.items()})
        with path.open('xb') as f:
            np.savez_compressed(f,genes=net.genes,nodes=net.nodes,minutes=CLOCKS,forced=forced,
                                partners=ids,**y)
        note['files'][path.name] = digest(path)
        print(mode,round(time.monotonic()-start,1),size,counts(y,forced,.001)['changed'],
              max(gap.values()),mass,flush=True)
    if any(digest(REPO/p)!=v for p,v in note['code'].items()):
        raise ValueError('Implementation changed')
    with (target/'issued.json').open('x') as out:
        print(json.dumps(note,indent=2,allow_nan=False),file=out)
    print(digest(target/'issued.json'))


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:]))
