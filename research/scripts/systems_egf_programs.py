"""Study 856. Each process can read only one assigned historical response panel."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import torch
import xgboost

from scripts import systems_response_basis as earlier
from scripts.systems_contact_response import AXES, OUTER, PAIRS, parents
from scripts.systems_promoters_issue import REPO, digest, guard, inventory, resources
from vhcell import systems_egf_programs as model

PLAN = '029d18c93db7e6afb954950fd6ad8f20e1d51759750f1b3e1587a1f931bdc195'
PRIOR = 'd296ae20d38d696f863b8219d2224a746d62a6b8e9b6c810896404df7960213f'
CODE = ('scripts/systems_egf_programs.py','src/vhcell/systems_egf_programs.py',
        'tests/test_systems_egf_programs.py',*earlier.CODE)


def stamp():
    return {f:digest(REPO/f) for f in CODE}


def select(previous,axes,ids,key):
    for name,value in axes.items():
        np.testing.assert_array_equal(previous[name],value)
    np.testing.assert_array_equal(previous['ids'],ids)
    names = earlier.model.BASE if key in PAIRS else earlier.model.NAMES
    np.testing.assert_array_equal(previous['names'],names)
    p = previous['log2_change']
    if p.shape!=(len(names),len(ids),17) or not np.isfinite(p).all():
        raise ValueError('Malformed earlier predictions')
    return p[[names.index(k) for k in model.EARLIER]]


def merge(fold,parts):
    if len(parts)!=4 or set(fold)!={0,1,2,3}:
        raise ValueError('Incomplete chromosome coverage')
    out = np.empty((len(model.NAMES),len(fold),17))
    for k,(ids,pred) in enumerate(parts):
        if (not np.array_equal(ids,np.flatnonzero(fold==k)) or not np.isfinite(pred).all()
                or pred.shape!=(len(model.NAMES),len(ids),17)):
            raise ValueError('Unexpected prediction coordinates')
        out[:,ids] = pred
    return out


def read_previous(folder,axes,ids,key):
    note = REPO/'results/systems_response_basis_issued.json'
    if digest(note)!=PRIOR:
        raise ValueError('Unrecognized historical release')
    parent = json.loads(note.read_bytes())['inputs'][key[0]]
    if key in PAIRS:
        outer = folder/('fold'+key[0])/'issued.json'
        if digest(outer)!=parent:
            raise ValueError('Unrecognized earlier calibration')
        parent = json.loads(outer.read_bytes())['inputs'][key]
    path = inventory(folder/('fold'+key),parent,['predictions.npz'])['predictions.npz']
    with np.load(path) as bank:
        return select(bank,axes,ids,key)


def restore(dest,key,pin,code,context):
    folder = dest/('fold'+key)
    path = inventory(folder,pin,['predictions.npz'])['predictions.npz']
    note = json.loads((folder/'issued.json').read_bytes())
    if (note['study']!=856 or note['key']!=key or note['plan']!=PLAN or note['code']!=code
            or note['context']!=context or note['source']!=earlier.SOURCE or note['prior']!=PRIOR):
        raise ValueError('Unregistered fit')
    with np.load(path) as f:
        np.testing.assert_equal(f['names'],model.BASE if key in PAIRS else model.NAMES)
        return {k:f[k] for k in (*AXES,'ids','log2_change')}


def execute(dest,key,context,pins):
    if key not in (*PAIRS,*OUTER,'join'):
        raise ValueError('Unregistered fit')
    joint = key=='join'
    before = OUTER if joint else ([] if key in PAIRS else parents(int(key)))
    lineage = dict(zip(before,pins,strict=True))
    out = dest/('issued' if joint else 'fold'+key)
    packet,receipt = out/'predictions.npz',out/'issued.json'
    line_root = dest.parent/'2026-12-19-systems-egf-context/issued'
    prior = dest.parent/'2026-12-18-systems-response-basis'
    allow = [packet,receipt,dest/'program.sha256',dest/'repo/docs/repeat_systems_egf_programs_plan.md']
    for parent in before:
        allow.extend(dest/('fold'+parent)/f for f in ('predictions.npz','issued.json'))
    if not joint:
        roots = [dest.parent/('2026-12-18-systems-'+name)/'issued' for name in earlier.SOURCE]
        files = ['metadata.npz','priors.npz','stability.npz','architecture.npz',
                 'occupancy.npz','train'+key[0]+'.npz','context.npz','profiles.npz']
        for home,name in zip(roots,files,strict=True):
            allow.extend((home/'issued.json',home/name))
        allow.extend((line_root/'issued.json',line_root/'profiles.npz',prior/('fold'+key[0])/'issued.json',
                      prior/('fold'+key)/'issued.json',prior/('fold'+key)/'predictions.npz'))
    sys.addaudithook(guard(allow))
    resources()
    code = stamp()
    plan = 'docs/repeat_systems_egf_programs_plan.md'
    frozen = {s[66:]:s[:64] for s in (dest/'program.sha256').read_text().splitlines()}
    if (frozen!={**code,plan:PLAN} or digest(REPO/plan)!=PLAN or digest(dest/'repo'/plan)!=PLAN
            or earlier.stamp()!=json.loads((REPO/'results/systems_response_basis_issued.json').read_bytes())['code']):
        raise ValueError('Code or plan changed')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous = {k:restore(dest,k,pin,code,context) for k,pin in lineage.items()}
    parts = [(k,p['ids'],p['log2_change']) for k,p in previous.items()]
    notes = {}
    if joint:
        axes = {k:previous['0'][k] for k in AXES}
        fold = earlier.folds(axes['chromosome'])
        pred = merge(fold,[(ids,p) for _,ids,p in parts])
        names = model.NAMES
        axes['fold'] = fold
        notes['nominee'] = names[0]
    else:
        paths = [inventory(d,pin,[f])[f] for d,pin,f in zip(roots,earlier.SOURCE.values(),files,strict=True)]
        axes,fold,(inputs,attrs,profiles),train,y = earlier.train_packet(paths,key)
        del attrs
        ids = np.flatnonzero(~train)
        estimates = read_previous(prior,axes,ids,key)
        context_file = inventory(line_root,context,['profiles.npz'])['profiles.npz']
        with np.load(context_file) as table:
            np.testing.assert_equal(table['genes'],axes['genes'])
            line = table['line']
            if line.shape!=(19301,1203) or len(set(table['line_names']))!=1203:
                raise ValueError('Unexpected cell line profiles')
        start = time.monotonic()
        def checkpoint():
            print('Training',key,round(time.monotonic()-start,1),flush=True)
            resources()
        raw = model.fit(inputs,profiles,line,y,train,guard=checkpoint)
        pred = np.concatenate((np.stack([raw[k] for k in model.NEW]),estimates))
        names = model.BASE
        if before:
            inner = model.crossfit(fold,int(key),parts)
            pred,notes['calibration'] = model.combine(inner,pred,y[train])
            names = model.NAMES
        axes['ids'] = ids
    for part in previous.values():
        for k in AXES:
            np.testing.assert_equal(part[k],axes[k])
    if not np.isfinite(pred).all() or code!=stamp():
        raise ValueError('Invalid prediction or changed code')
    out.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,**axes,names=names,log2_change=pred)
    issue = dict(study=856,plan=PLAN,key=key,code=code,source=earlier.SOURCE,prior=PRIOR,
                 context=context,names=names,shape=pred.shape,inputs=lineage,files={packet.name:digest(packet)},
                 numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__,
                 xgboost=xgboost.__version__,**notes)
    with receipt.open('x') as f:
        print(json.dumps(issue,indent=2,allow_nan=False),file=f)
    print(receipt.name,digest(receipt),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3],sys.argv[4:])
