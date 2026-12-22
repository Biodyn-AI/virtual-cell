"""Generate all canonical-site forecasts without consulting the assessment assays."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from scripts.systems_promoters_issue import ATLAS, REPO, digest, guard, inventory, resources
from vhcell.systems_site_kinetics import outputs

PLAN = '336bfaeee7b01f22692466133f6b9d4bacd1589ea844a83b55de7c0ea5dc3b1d'
GRAPH = '49c295c23d778fc5cb3047f2091a83cd6110a1e323f418d0c2d72270dde8e4f1'
CLASSES = '5c961def692b63d2417e0cc62c30e1b1750af5f513c118718333c970aeef507c'
DRIVER = '30766bf9cd97177459d597bc99441ec5a20b11ef3296d883c8b5c9c6e97f5c8c'
LABELS = {'MAPK1':'ERK','MAPK3':'ERK','AKT1':'AKT','AKT2':'AKT','MAP2K1':'MEK',
          'MAP2K2':'MEK','RPS6KA1':'RSK','RPS6KA2':'RSK','RPS6KA3':'RSK',
          'RPS6KA4':'RSK','RPS6KB1':'S6K','RPS6KB2':'S6K','MTOR':'MTOR',
          'GSK3B':'GSK3B','EGFR':'EGFR'}
POINTS = {'Feng':[0,2,4,8,12],'Gross':[0,60,240,480,1440,2880]}


def audit(paths):
    existing = guard(paths)
    allowed = {os.path.realpath(p) for p in paths}

    def hook(event,args):
        existing(event,args)
        if event=='open' and isinstance(args[0],(bytes,str)):
            name = os.path.realpath(os.fsdecode(args[0]))
            if name not in allowed and ('/results/' in name or name.endswith(('.npz','.gz',
                    '.csv','.txt','.tsv','.xls','.xlsx','.json','.npy'))):
                raise PermissionError(name)
    return hook


def mapped(nodes,mapping):
    index = {x:i for i,x in enumerate(nodes)}
    if not set(mapping)<=set(index) or len(index)!=len(nodes):
        raise ValueError('Unmapped activity')
    return np.array([index[k] for k in mapping]),list(mapping.values())


def channel(bank,reference,columns):
    idx = {x:i for i,x in enumerate(bank['sensors'])}
    if not set(columns)<=set(idx) or len(idx)!=len(bank['sensors']):
        raise ValueError('Missing sensor')
    return np.column_stack([bank['minutes'],bank[reference][[idx[k] for k in columns]].T])


def wiring(graph,classes):
    for k in ('site','operation','enzyme_gene','enzyme_accession'):
        if not np.array_equal(graph[k],classes[k]):
            raise ValueError('Misaligned biochemical classes')


def inputs(roots):
    sites = inventory(roots['graph']/'issued',GRAPH,['graph.npz'])
    biochemical = inventory(roots['classes']/'issued',CLASSES,['classes.npz'])
    network = inventory(roots['atlas']/'issued',ATLAS,['metadata.npz','signaling.npz'])
    with np.load(sites['graph.npz']) as f:
        graph = dict(f)
    with np.load(biochemical['classes.npz']) as f:
        classes = dict(f)
    wiring(graph,classes)
    with np.load(network['metadata.npz']) as f:
        np.testing.assert_array_equal(graph['genes'],f['genes'])
    axis = {g:i for i,g in enumerate(graph['genes'])}
    indices = np.array([axis[s] for s in graph['nodes']])
    if len(indices)!=6543 or len(graph['site_activity'])!=4937 or len(graph['operation'])!=7517:
        raise ValueError('Graph coverage changed')
    signal = sparse.load_npz(network['signaling.npz']).tocsr()
    return graph,classes,signal[indices][:,indices]


def issue(dest,atlas,graph_root,classes_root,model,*pins):
    sources = dict(zip(('Feng','Gross','Feng_zero'),pins,strict=True))
    roots = dict(atlas=atlas,graph=graph_root,classes=classes_root)
    allowed = [r/'issued'/'issued.json' for r in roots.values()]
    allowed.extend([atlas/'issued'/k for k in ('metadata.npz','signaling.npz')])
    allowed.extend([graph_root/'issued/graph.npz',classes_root/'issued/classes.npz'])
    allowed.extend([model/k/v for k in sources for v in ('tight.npz','issued.json')])
    target = dest/'issued'
    allowed.extend([target/v for v in ('Feng.npz','Gross.npz','issued.json')])
    sys.addaudithook(audit(allowed))
    if digest(REPO/'docs/repeat_systems_site_kinetics_plan.md')!=PLAN:
        raise ValueError('Plan changed')
    code = ['scripts/systems_site_kinetics_issue.py','src/vhcell/systems_site_kinetics.py',
            'scripts/systems_promoters_issue.py','scripts/systems_proteostasis_issue.py',
            'scripts/systems_site_drivers.py','scripts/systems_cell_issue.py']
    receipt = dict(study=659,plan=PLAN,nominee='balance',graph=GRAPH,classes=CLASSES,
                   atlas=ATLAS,programs=sources,mapping=LABELS,files={},panels={},
                   code={p:digest(REPO/p) for p in code})
    graph,classes,signal = inputs(roots)
    forced,labels = mapped(graph['nodes'],LABELS)
    drives = {}
    for key,pin in sources.items():
        path = inventory(model/key,pin,['tight.npz'])['tight.npz']
        doc = json.loads((model/key/'issued.json').read_bytes())
        if (doc['plan']!=DRIVER or doc['program']!=key or doc['code']['scripts/systems_site_drivers.py']
                !=receipt['code']['scripts/systems_site_drivers.py']
                or max(doc['precision'][t+'_abs'] for t in ('own','matched'))>.001):
            raise ValueError('Unrecognized upstream simulation')
        with np.load(path) as f:
            drives[key] = {r:channel(f,r,labels) for r in ('own','matched')}
    target.mkdir()
    def report(mode):
        resources()
        print(mode,flush=True)
    for program,minutes in POINTS.items():
        print(program,flush=True)
        reference = 'own' if program=='Feng' else 'matched'
        main = drives[program][reference]
        alternate = drives['Feng_zero']['own'] if program=='Feng' else main
        other = drives[program]['matched' if reference=='own' else 'own']
        bank,state,details = outputs(graph,classes,signal,forced,main,alternate,other,
                    np.array(minutes),forced[:2],forced[2:4],report)
        matrix = np.stack(list(bank.values()))
        if (matrix.shape!=(len(bank),len(minutes),4937) or np.any(matrix[:,0])
                or not np.isfinite(matrix).all() or list(bank)[0]!='balance'):
            raise ValueError('Invalid site matrix')
        np.testing.assert_allclose(np.log2(2*state['occupancy']),bank['balance'],atol=2.e-15)
        count = np.max(abs(bank['balance']),axis=0)
        details.update(moved={str(x):int((count>x).sum()) for x in (0.,1.e-6,.001,.01,.1)},
                       peak=float(count.max()),minimum=float(state['occupancy'].min()),
                       maximum=float(state['occupancy'].max()))
        print(details,flush=True)
        filename = program+'.npz'
        with (target/filename).open('xb') as f:
            np.savez_compressed(f,names=list(bank),predictions=matrix,minutes=minutes,
                   nodes=graph['nodes'],occupancy=state['occupancy'],activity=state['activity'],
                   adaptation=state['adaptation'],accession=graph['accession'],
                   position=graph['position'],residue=graph['residue'])
        if receipt.setdefault('methods',list(bank))!=list(bank):
            raise ValueError('Model roster changed')
        receipt['panels'][program] = details
        receipt['files'][filename] = digest(target/filename)
    if any(digest(REPO/k)!=v for k,v in receipt['code'].items()):
        raise ValueError('Model implementation changed')
    with (target/'issued.json').open('x') as out:
        print(json.dumps(receipt,indent=2,allow_nan=False),file=out)
    print(digest(target/'issued.json'))


if __name__=='__main__':
    issue(*map(Path,sys.argv[1:6]),*sys.argv[6:])
