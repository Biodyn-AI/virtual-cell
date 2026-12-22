"""Run one coupled cell with linked kinase occupancy, regulatory state and translation."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse

from scripts import systems_site_kinetics_issue as sites
from scripts import systems_protein_rates_issue as rates
from scripts.systems_promoters_issue import (ATLAS,CHROMATIN,STABILITY,REPO,assemble,
    configure,inventory,digest,load,resources,validate)
from vhcell.systems_cell import CLOCKS
from vhcell.systems_protein_rates import partners
from vhcell.systems_site_cell import integrate, degrees, MODES
from vhcell.systems_site_kinetics import Circuit

PLAN = '53013625f0fc8370b7ed5cd81413838d8dbc57c85d789d3f91722299c61007a3'
PROTEIN = '7e825413523fcf6421b79fd88fb86baf675e221bb1fb90b90c191dcddf97c515'
GROSS = '42fef17e12ea40a90856ca5b1928e210c9243d585181dd2fca01a3d1be422778'
PROJECTIONS = {'unit_protein':'unit_min','dundee':'with_dundee_min',
               'native_protein':'native_min','shuffle_protein':'protein_shuffle_min'}
BANK = {'atlas':(ATLAS,'metadata.npz','signaling.npz','transcription.npz','gpr.npz','pathways.npz'),
        'graph':(sites.GRAPH,'graph.npz'),'classes':(sites.CLASSES,'classes.npz'),
        'stability':(STABILITY,'stability.npz'),'chromatin':(CHROMATIN,'priors.npz'),
        'clocks':(PROTEIN,'priors.npz')}
STAMPS = ('scripts/systems_site_cell_issue.py','src/vhcell/systems_site_cell.py',
          'scripts/systems_promoters_issue.py','src/vhcell/systems_promoters.py',
          'scripts/systems_proteostasis_issue.py','src/vhcell/systems_proteostasis.py',
          'scripts/systems_site_kinetics_issue.py','src/vhcell/systems_site_kinetics.py',
          'scripts/systems_protein_rates_issue.py','src/vhcell/systems_protein_rates.py',
          'scripts/systems_site_drivers.py','src/vhcell/systems_cell.py')


def prepare_clock(native,bank,mode):
    column = PROJECTIONS.get(mode,'protein_half_min')
    values = bank[column]
    ids = np.isfinite(native)
    if (not np.array_equal(native,bank['native_min'],equal_nan=True)
            or not np.array_equal(values[ids],native[ids])
            or np.isinf(values).any() or np.any(values<=0)):
        raise ValueError('Protein clock changed')
    return values


def rearrange(links):
    rng = np.random.default_rng(661)
    degree = links.getnnz(1)
    order = np.arange(len(degree))
    for value in np.unique(degree):
        ids = np.flatnonzero(degree==value)
        order[ids] = rng.permutation(ids)
    return links[order][:,order]


def counts(y,forced,threshold):
    moved = {}
    for key,v in y.items():
        if key in ('site_abundance','free'):
            continue
        active = abs(v).max(0)>threshold
        if key=='activity':
            active[forced] = False
        moved[key] = int(active.sum())
    return dict(by_group=moved,changed=sum(moved.values()))


def inspect_driver(receipt):
    if (receipt.get('program')!='Gross' or receipt.get('plan')!=sites.DRIVER
            or max(receipt['precision'][t+'_abs'] for t in ('own','matched'))>.001):
        raise ValueError('Invalid native drivers')


def read(roots,native,table):
    graph,classes,signal = sites.inputs(roots)
    forced,labels = sites.mapped(graph['nodes'],sites.LABELS)
    files = inventory(roots['atlas']/'issued',ATLAS,BANK['atlas'][1:])
    with np.load(files['metadata.npz']) as f:
        meta = dict(f)
    layers = {k:sparse.load_npz(files[k+'.npz']).tocsr()
              for k in ('signaling','transcription','pathways','gpr')}
    chrom = load(roots['chromatin'],CHROMATIN,'priors.npz',(
        'genes','channels','available','overlap_bp','upstream_bp','promoter_shared'))
    clocks = load(roots['stability'],STABILITY,'stability.npz',(
        'genes','native_min','rna_half_min','rna_shuffle_min'))
    validate(meta,chrom,clocks)
    turnover = load(roots['clocks'],PROTEIN,'priors.npz',(
        'genes','protein_half_min',*PROJECTIONS.values()))
    np.testing.assert_array_equal(meta['genes'],turnover['genes'])
    path = inventory(native,GROSS,['tight.npz'])['tight.npz']
    inspect_driver(json.loads((native/'issued.json').read_bytes()))
    with np.load(path) as f:
        driver = sites.channel(f,'matched',labels)
    if digest(table)!=rates.INPUTS['complexes.json']:
        raise ValueError('Unrecognized assemblies')
    relationships = partners(meta['genes'],np.ones(len(meta['genes']),bool),
                             json.loads(table.read_bytes()))
    return meta,layers,chrom,clocks,turnover,driver,relationships,graph,classes,signal,forced


def issue(dest,native,table,*paths):
    roots = dict(zip(BANK,paths,strict=True))
    target = dest/'issued'
    sources = [roots[k]/'issued'/name for k,(_, *names) in BANK.items()
               for name in ('issued.json',*names)]
    outputs = [target/(k+'.npz') for k in MODES]
    sys.addaudithook(sites.audit([*sources,native/'tight.npz',native/'issued.json',table,
                                  *outputs,target/'issued.json']))
    if digest(REPO/'docs/repeat_systems_site_cell_plan.md')!=PLAN:
        raise ValueError('Changed plan')
    note = dict(plan=PLAN,study=661,nominee='coupled',inputs={k:v[0] for k,v in BANK.items()},
                native=GROSS,complexes=rates.INPUTS['complexes.json'],minutes=CLOCKS,
                code={k:digest(REPO/k) for k in STAMPS},modes={},files={})
    meta,layers,chrom,clocks,turnover,driver,links,graph,classes,signal,forced = read(roots,native,table)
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
        circuit = Circuit(graph,classes,signal,forced,'no_feedback' if mode=='no_site_feedback' else 'balance')
        relation = rearrange(links) if mode=='shuffle_complex' else links
        ids = np.flatnonzero(relation.getnnz(1)>0)
        model = net,switch,circuit,graph['substrate_gene'],relation
        size = degrees(*model)
        if mode=='coupled':
            note['coordinates'] = dict(total=size,forced=len(forced),coding=len(net.genes),
                 activities=circuit.n,sites=circuit.m,complexes=len(ids),edges=int(relation.nnz),
                 shortcuts_removed=circuit.removed,feedback_sites=int(circuit.feedback.nnz))
        if note['coordinates']['total']!=size:
            raise ValueError('Inconsistent dimensions')
        y = integrate(*model,driver,np.array(CLOCKS),mode,2 if mode=='half_step' else 1)
        if mode=='coupled':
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
