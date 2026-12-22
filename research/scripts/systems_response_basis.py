"""Study 776. Issue one masked profile and kinetics fit or join four frozen forecasts."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import torch
import xgboost

from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from scripts.systems_polymerase_controls import folds
from vhcell import systems_response_basis as model

from scripts import systems_cis_dynamics as cis
from scripts.systems_contact_response import CLOCKS, AXES, PAIRS, OUTER, parents, split

PLAN = '98d3ffba6630dc2fcbda4c9516a811b2631d1c51bd686c21a4374d8135bf55a6'
SOURCE = {**cis.SOURCE,
          'decay-atlas':'068df1ac64bfaee4541b4a74ed8636a0c8914c741b84d0dd6beb327ede4a25cd',
          'cell-profiles':'3940b4e16f615c9ebff95b5a3551657016607c11bca92cc8d7b322ed5606ee8e'}
PRIOR = {
    '0': 'c46619e566556a47c07c8c695a1193e796730b12695ec96f01fbc031f25cc4f5',
    '1': 'a2439478775a9af8a2737ddfb85ab73ef619462b7d900c850f6348c84c191393',
    '2': 'afe512b7fe5387166d1dedc74ff9372e89cd144360e5da290288e33681bff140',
    '3': '1802993b87e4d1fb1b42ebde1b33fc453ba4470e50b7687690d16e8ee08ef5fd',
    '12': 'b4a6fb2182d714163bcbd01ff929f21ac55750e40b23a7583386b0cafbb70c93',
    '13': '62f627e4730267151aafc229a3e130436c33704ddda43badf8fdaa82589ba1bf',
    '23': '4944da2cba46b5bb7731ef1acb362b37387c3dc117275df12a621501b33ab9c6',
    '01': '1b3795e454851bb16f691a15080c6587aa1e51be995fa1ffef0c4916b4b1d5c8',
    '02': '91e8841a3f4f00efbbc54a578fa7ccc845d1b30459ee8d719cc7899025c51e4c',
    '03': '52b63fc16c6ff9585a3dd37dfea3a7263f27fb05683fbea3974e070d396c7894'
}
CODE = ('src/vhcell/systems_response_basis.py','scripts/systems_response_basis.py',
        'tests/test_systems_response_basis.py','tests/test_systems_response_basis_issue.py',
        'scripts/systems_polymerase_controls.py','scripts/systems_promoters_issue.py',
        'scripts/systems_proteostasis_issue.py','scripts/systems_cell_issue.py',
        'scripts/systems_contact_response.py','src/vhcell/systems_contact_response.py',
        'scripts/systems_cis_dynamics.py','src/vhcell/systems_cis_dynamics.py',
        'scripts/systems_decay_inference.py','src/vhcell/systems_decay_inference.py')



def stamp():
    return {k:digest(REPO/k) for k in CODE}


def select(previous,axes,ids,key):
    """Match the exact split before reading uncalibrated estimates of the same rows."""
    for name,value in axes.items():
        np.testing.assert_array_equal(previous[name],value)
    np.testing.assert_array_equal(previous['ids'],ids)
    names = cis.model.BASE if key in PAIRS else cis.model.NAMES
    np.testing.assert_array_equal(previous['names'],names)
    forecast = previous['log2_change']
    if forecast.shape!=(len(names),len(ids),17) or not np.isfinite(forecast).all():
        raise ValueError('Malformed earlier forecast')
    return {name:forecast[names.index(name)].copy() for name in model.EARLIER}


def profiles(block,rows):
    for name,n in (('cell',155),('tissue',51)):
        v = block[name]
        labels = block[name+'_names']
        if (v.shape!=(rows,n) or labels.shape!=(n,) or len(set(labels))!=n
                or np.isinf(v).any() or (v<0).any()):
            raise ValueError('Invalid expression profile')
    return block['cell'],block['tissue']


def crossfit(fold,outer,parts):
    expected = set(parents(outer))
    out = np.empty((len(model.BASE),len(fold),17))
    covered = np.zeros(len(fold),int)
    for key,ids,pred in parts:
        if (key not in expected or pred.shape!=(len(model.BASE),len(ids),17)
                or not np.isfinite(pred).all()
                or not np.array_equal(ids,np.flatnonzero(np.isin(fold,list(map(int,key)))))):
            raise ValueError('Invalid pair forecast')
        expected.remove(key)
        inner = fold[ids]!=outer
        covered[ids[inner]] += 1
        out[:,ids[inner]] = pred[:,inner]
    if expected or not np.array_equal(covered,fold!=outer):
        raise ValueError('Incomplete inner predictions')
    return dict(zip(model.BASE,out[:,fold!=outer],strict=True))


def merge(fold,parts):
    if len(parts)!=4 or set(fold)!={0,1,2,3}:
        raise ValueError('Missing fold')
    pred = np.empty((len(model.NAMES),len(fold),17))
    for k,(ids,values) in enumerate(parts):
        if (not np.array_equal(ids,np.flatnonzero(fold==k)) or not np.isfinite(values).all()
                or values.shape!=(len(model.NAMES),len(ids),17)):
            raise ValueError('Invalid forecast axes')
        pred[:,ids] = values
    return pred


def restore(dest,key,pin,code):
    folder = dest/('fold'+key)
    path = inventory(folder,pin,['predictions.npz'])['predictions.npz']
    note = json.loads((folder/'issued.json').read_bytes())
    if (note['source']!=SOURCE or note['key']!=key or note['plan']!=PLAN
            or note['code']!=code or note['study']!=776):
        raise ValueError('Incorrect parent receipt')
    with np.load(path) as f:
        np.testing.assert_array_equal(f['names'],model.BASE if key in PAIRS else model.NAMES)
        return {k:f[k] for k in (*AXES,'ids','log2_change')}


def train_packet(paths,key):
    # Immediately mask the additional fold when generating calibration predictions.
    with np.load(paths[5]) as f:
        axes = {k:f[k] for k in AXES}
        fold = f['fold']
        train,y = split(f['log2_change'],fold,key)
    np.testing.assert_array_equal(fold,folds(axes['chromosome']))
    series,minutes = zip(*[(k,t) for k,v in CLOCKS.items() for t in v],strict=True)
    np.testing.assert_array_equal(axes['series'],series)
    np.testing.assert_array_equal(axes['minutes'],minutes)
    if len(set(axes['genes']))!=19301:
        raise ValueError('Changed gene roster')
    blocks = []
    for path in [*paths[:5],*paths[6:]]:
        with np.load(path) as f:
            np.testing.assert_array_equal(f['genes'],axes['genes'])
            if 'chromosome' in f:
                np.testing.assert_array_equal(f['chromosome'],axes['chromosome'])
            blocks.append(dict(f))
    x = cis.design(*blocks[:5],axes['series'],axes['minutes'])
    architecture,context = blocks[3],blocks[5]
    for name in ('valid','transcript'):
        np.testing.assert_array_equal(architecture[name],context[name])
    attrs = (architecture['features'],context['features'],context['codons'],context['pairs'])
    return axes,fold,(x,attrs,profiles(blocks[6],len(fold))),train,y


def execute(dest,key,pins):
    joint = key=='join'
    if key not in (*PAIRS,*OUTER,'join'):
        raise ValueError('Unregistered fit')
    before = OUTER if joint else ([] if key in PAIRS else parents(int(key)))
    parents_by_key = dict(zip(before,pins,strict=True))
    out = dest/('issued' if joint else 'fold'+key)
    packet,receipt = out/'predictions.npz',out/'issued.json'
    roots = [] if joint else [dest.parent/('2026-12-18-systems-'+name)/'issued' for name in SOURCE]
    files = [] if joint else ['metadata.npz','priors.npz','stability.npz','architecture.npz',
                              'occupancy.npz','train'+key[0]+'.npz','context.npz','profiles.npz']
    allow = [packet,receipt,dest/'plan.md',dest/'program.json']
    for home,name in zip(roots,files,strict=True):
        allow.extend((home/'issued.json',home/name))
    for parent in before:
        allow.extend(dest/('fold'+parent)/f for f in ('predictions.npz','issued.json'))
    if not joint:
        prior = dest.parent/'2026-12-18-systems-cis-dynamics'/('fold'+key)
        allow.extend((prior/'issued.json',prior/'predictions.npz'))
    sys.addaudithook(guard(allow))
    resources()
    code = stamp()
    if (digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_response_basis_plan.md')!=PLAN
            or json.loads((dest/'program.json').read_bytes())!=code):
        raise ValueError('Unregistered plan or code')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous = {k:restore(dest,k,pin,code) for k,pin in parents_by_key.items()}
    notes = {}
    if joint:
        axes = {k:previous['0'][k] for k in AXES}
    else:
        paths = [inventory(d,pin,[f])[f] for d,pin,f in zip(roots,SOURCE.values(),files,strict=True)]
        axes,fold,blocks,train,y = train_packet(paths,key)
        path = inventory(prior,PRIOR[key],['predictions.npz'])['predictions.npz']
        with np.load(path) as f:
            earlier = select(f,axes,np.flatnonzero(~train),key)
        notes['prior_fold'] = PRIOR[key]
    for part in previous.values():
        for k,v in axes.items():
            np.testing.assert_array_equal(part[k],v)
    if joint:
        names = model.NAMES
        axes['fold'] = folds(axes['chromosome'])
        pred = merge(axes['fold'],[(p['ids'],p['log2_change']) for p in previous.values()])
        notes['nominee'] = names[0]
    else:
        started = time.monotonic()
        calls = 0
        def checkpoint():
            nonlocal calls
            calls += 1
            if calls%4==1:
                print('Training',key,calls,round(time.monotonic()-started,1),flush=True)
                resources()
        base = model.fit(*blocks,y,train,guard=checkpoint)
        base.update(earlier)
        if previous:
            rows = [(k,p['ids'],p['log2_change']) for k,p in previous.items()]
            cross = crossfit(fold,int(key),rows)
            estimates,weights,gaps = model.combine(base,cross,y[train])
            notes.update(weights=weights,optimality=gaps,median=base['median'][0].tolist())
            names = model.NAMES
        else:
            estimates,names = base,model.BASE
        pred = np.stack([estimates[n] for n in names])
        axes['ids'] = np.flatnonzero(~train)
    if not np.isfinite(pred).all() or code!=stamp():
        raise ValueError('Invalid prediction or changed code')
    out.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,**axes,names=names,log2_change=pred)
    issue = dict(study=776,plan=PLAN,key=key,code=code,source=SOURCE,names=names,
        shape=pred.shape,inputs=parents_by_key,files={packet.name:digest(packet)},
        numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__,
        xgboost=xgboost.__version__,**notes)
    with receipt.open('x') as f:
        print(json.dumps(issue,indent=2,allow_nan=False),file=f)
    print(receipt.name,digest(receipt),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
