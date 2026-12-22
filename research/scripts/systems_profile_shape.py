"""Study 784. Issue one masked profile and kinetics fit or join four frozen forecasts."""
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
from vhcell import systems_profile_shape as model
from scripts import systems_response_basis as old
from scripts.systems_contact_response import AXES, PAIRS, OUTER, parents

PLAN = 'cbe86b106ec545e89be04c849b7147fd677f05f67e91a60b5b4ccbbe47280ff7'
SOURCE = old.SOURCE
PRIOR = {
    '0': '1b9843b6bfd09ec354e8652d268a3662dcc4b70fb1c9899f43a28248a093fb8c',
    '1': '7b161e72cc0710af517ef798493bf85b5c84b5fe98e1f0344872d26af482e884',
    '2': 'cdffffa9e3d11f3e3ff12a1d9a87befdfdeb00b765d5c51286e388e065fbba98',
    '3': '624074282f501b35bd19734d77a2339b6228afad711a263d96aac3e5b1e87d92',
    '12': 'c3503b7a6c69287cac6c2123c23f4b88f36791b2d6a3fc4a51c4657cbc798762',
    '13': 'a0f4990c4b25c570c3555f28ad33a6d4f1be603a50c5c9e0ba6d6edf5a431068',
    '23': '968a0dcc796ef34843ac55569c1b242e83c4d4120fca1a2a0421f7fe4f11c16e',
    '01': '15cc8d76590dd4567b10ec82bb32d830a7e5f8064503c3b306456163a0f7334e',
    '02': 'ba6be8c6d73024749ff7a019244c9e0d2ea1459e3778ea6d41c781d0efefee78',
    '03': '2eabb8d6a3b4ff45da88a6e3b2ee38ad1897cd3f80c3014c8db9a03d53f4d156'
}
CODE = (*old.CODE,'src/vhcell/systems_profile_shape.py','scripts/systems_profile_shape.py',
        'tests/test_systems_profile_shape.py','tests/test_systems_profile_shape_issue.py')


def stamp():
    return {k:digest(REPO/k) for k in CODE}


def select(basis,cis,axes,ids,key):
    """Use only the original uncalibrated outputs from both matching fits."""
    earlier = old.select(cis,axes,ids,key)
    for name,value in axes.items():
        np.testing.assert_array_equal(basis[name],value)
    np.testing.assert_array_equal(basis['ids'],ids)
    names = old.model.BASE if key in PAIRS else old.model.NAMES
    np.testing.assert_array_equal(basis['names'],names)
    forecasts = basis['log2_change']
    if forecasts.shape!=(len(names),len(ids),17) or not np.isfinite(forecasts).all():
        raise ValueError('Malformed basis packet')
    for name in model.EARLIER:
        if name not in earlier:
            earlier[name] = forecasts[names.index(name)].copy()
    return earlier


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
            or note['code']!=code or note['study']!=784):
        raise ValueError('Incorrect parent receipt')
    with np.load(path) as f:
        np.testing.assert_array_equal(f['names'],model.BASE if key in PAIRS else model.NAMES)
        return {k:f[k] for k in (*AXES,'ids','log2_change')}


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
        basis = dest.parent/'2026-12-18-systems-response-basis'/('fold'+key)
        for folder in (prior,basis):
            allow.extend((folder/'issued.json',folder/'predictions.npz'))
    sys.addaudithook(guard(allow))
    resources()
    code = stamp()
    if (digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_profile_shape_plan.md')!=PLAN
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
        axes,fold,blocks,train,y = old.train_packet(paths,key)
        path = inventory(prior,old.PRIOR[key],['predictions.npz'])['predictions.npz']
        second = inventory(basis,PRIOR[key],['predictions.npz'])['predictions.npz']
        with np.load(path) as f,np.load(second) as b:
            earlier = select(b,f,axes,np.flatnonzero(~train),key)
        notes['cis_fold'] = old.PRIOR[key]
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
            if calls<=4:
                print('Training',key,calls,round(time.monotonic()-started,1),flush=True)
                resources()
        base = model.fit(blocks[0],blocks[2],y,train,guard=checkpoint)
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
    issue = dict(study=784,plan=PLAN,key=key,code=code,source=SOURCE,names=names,
        shape=pred.shape,inputs=parents_by_key,files={packet.name:digest(packet)},
        numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__,
        xgboost=xgboost.__version__,**notes)
    with receipt.open('x') as f:
        print(json.dumps(issue,indent=2,allow_nan=False),file=f)
    print(receipt.name,digest(receipt),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
