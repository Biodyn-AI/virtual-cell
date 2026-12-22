"""Study 860. One isolated rank fit per chromosome split, then a label-free join."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import systems_egf_programs as programs
from scripts.systems_contact_response import OUTER, PAIRS, parents
from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from vhcell import systems_egf_rank as model

RANK = 'd7282387b13650daa14a04881bc1511f2872cbfbf83de53b4c41de8aa9720efa'
CONTEXT = '773487e6f37345fe4f63b22fb2686bcf20b21d17c0e25be4a6b5abc53181ef8c'
PLAN = '01441406f7723a73e90b3fd0fd2142155cd6775938048146508e04e861e6213a'
PROTO = 'docs/repeat_systems_egf_rank_plan.md'
CODE = ('src/vhcell/systems_egf_rank.py','scripts/systems_egf_rank.py','tests/test_systems_egf_rank.py',
        *programs.CODE)
SERIES = ('GSE33538','GSE53405','GSE14987')
COLUMNS = [0,1,2,3,4,13,14,15]


def stamp():
    return {f:digest(REPO/f) for f in CODE}


def join_labels(fold,key,log2,arrays):
    hold = np.isin(fold,list(map(int,key)))
    if log2.shape!=(len(fold),17) or not np.isnan(log2[hold]).all():
        raise ValueError('Leaking history')
    y = np.full((len(fold),8+len(arrays)),np.nan)
    y[:,:8] = log2[:,COLUMNS]
    for j,packet in enumerate(arrays):
        train,test = packet['train'],packet['test']
        if (hold[train].any() or not hold[test].all() or (np.diff(train)<=0).any()
                or (np.diff(test)<=0).any() or train.shape!=packet['y'].shape
                or not np.isfinite(packet['y']).all() or (np.abs(packet['y'])>1).any()):
            raise ValueError('Wrong rank panel')
        y[train,8+j] = packet['y']
    return y


def restore(dest,key,pin,code):
    folder = dest/('fold'+key)
    path = inventory(folder,pin,['predictions.npz'])['predictions.npz']
    note = json.loads((folder/'issued.json').read_bytes())
    if (note['study']!=860 or note['key']!=key or note['plan']!=PLAN or note['code']!=code
            or note['context']!=CONTEXT or note['rank']!=RANK or note['sources']!=programs.earlier.SOURCE):
        raise ValueError('Different parent fit')
    with np.load(path) as f:
        np.testing.assert_equal(f['names'],model.BASE if key in PAIRS else model.NAMES)
        np.testing.assert_equal(f['series'],SERIES)
        p = dict(f)
    np.testing.assert_equal(p['ids'],np.flatnonzero(np.isin(p['fold'],list(map(int,key)))))
    if (p['pred'].shape!=(len(p['names']),len(p['ids']),3)
            or not np.isfinite(p['pred']).all() or (np.abs(p['pred'])>1).any()):
        raise ValueError('Invalid parent forecasts')
    return p


def layout(visible,key):
    return [visible/s/('fold'+key+'.npz') for s in SERIES]


def execute(dest,key,pins):
    joint = key=='join'
    if key not in (*PAIRS,*OUTER,'join'):
        raise ValueError('Unknown exclusion')
    before = OUTER if joint else (parents(int(key)) if key in OUTER else [])
    lineage = dict(zip(before,pins,strict=True))
    out = dest/('issued' if joint else 'fold'+key)
    packet,receipt = out/'predictions.npz',out/'issued.json'
    line_root = dest.parent/'2026-12-19-systems-egf-context/issued'
    rank = dest.parent/'2026-12-19-systems-egf-rank-folds/issued'
    allow = [packet,receipt,dest/'program.sha256',dest/'repo'/PROTO]
    for parent in before:
        allow.extend(dest/('fold'+parent)/f for f in ('predictions.npz','issued.json'))
    sources = programs.earlier.SOURCE
    if not joint:
        roots = [dest.parent/('2026-12-18-systems-'+name)/'issued' for name in sources]
        files = ['metadata.npz','priors.npz','stability.npz','architecture.npz',
                 'occupancy.npz','train'+key[0]+'.npz','context.npz','profiles.npz']
        for home,name in zip(roots,files,strict=True):
            allow.extend((home/'issued.json',home/name))
        allow.extend((line_root/'issued.json',line_root/'profiles.npz',rank/'issued.json'))
        visible = layout(rank/'visible',key)
        allow.extend(visible)
        calibration = {}
        for pair in before:
            inner = pair.replace(key,'')
            calibration[inner] = layout(rank/'calibration',key+'_'+inner)
            allow.extend(calibration[inner])
    sys.addaudithook(guard(allow))
    resources()
    code = stamp()
    frozen = {s[66:]:s[:64] for s in (dest/'program.sha256').read_text().splitlines()}
    if frozen!={**code,PROTO:PLAN} or digest(REPO/PROTO)!=PLAN or digest(dest/'repo'/PROTO)!=PLAN:
        raise ValueError('Code or plan changed')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    previous = {k:restore(dest,k,pin,code) for k,pin in lineage.items()}
    notes = {}
    if joint:
        fold = previous['0']['fold']
        axes = {k:previous['0'][k] for k in ('genes','chromosome')}
        names = model.NAMES
        ids = np.arange(len(fold))
        pred = np.full((len(names),len(fold),3),np.nan)
        for part in previous.values():
            pred[:,part['ids']] = part['pred']
        notes['nominee'] = names[0]
    else:
        if digest(rank/'issued.json')!=RANK:
            raise ValueError('Unrecognized response registration')
        registered = json.loads((rank/'issued.json').read_bytes())
        def read(path):
            role = path.parent.parent.name
            if role not in ('visible','calibration') or digest(path)!=registered[role]['/'.join(path.parts[-2:])]:
                raise ValueError('Unauthorized response file')
            with np.load(path) as f:
                return dict(f)
        arrays = list(map(read,visible))
        paths = [inventory(d,pin,[f])[f] for d,pin,f in zip(roots,sources.values(),files,strict=True)]
        meta,fold,(inputs,attrs,profiles),train,log2 = programs.earlier.train_packet(paths,key)
        del attrs
        axes = {k:meta[k] for k in ('genes','chromosome')}
        y = join_labels(fold,key,log2,arrays)
        del log2
        np.testing.assert_equal(meta['series'][COLUMNS],['GSE69822']*5+['GSE152409']*2+['GSE282654'])
        inputs = replace(inputs,series=np.array([0]*5+[1,1,2,3,4,5]),
                         minutes=np.r_[meta['minutes'][COLUMNS],120,240,120])
        context = inventory(line_root,CONTEXT,['profiles.npz'])['profiles.npz']
        with np.load(context) as f:
            np.testing.assert_equal(f['genes'],meta['genes'])
            line = f['line']
            column, = np.flatnonzero(f['line_names']=='MCF-10A')
        started = time.monotonic()
        def checkpoint():
            print('Training',key,round(time.monotonic()-started,1),flush=True)
            resources()
        pred = model.fit(inputs,profiles,line,column,y,train,guard=checkpoint)
        names = model.BASE
        ids = np.flatnonzero(~train)
        if before:
            combined = []
            for j,s in enumerate(SERIES):
                parts = []
                for pair,part in previous.items():
                    inner = pair.replace(key,'')
                    labels = read(calibration[inner][j])
                    parts.append((int(inner),part['ids'],part['pred'][:,:,j],labels['test'],labels['y']))
                inner,truth = model.align(int(key),fold,arrays[j]['train'],parts)
                p,notes[s] = model.combine(inner,pred[:,:,j],truth)
                combined.append(p)
            pred = np.stack(combined,axis=2)
            names = model.NAMES
    for part in previous.values():
        np.testing.assert_equal(part['fold'],fold)
        for k,v in axes.items():
            np.testing.assert_equal(part[k],v)
    if not np.isfinite(pred).all() or code!=stamp():
        raise ValueError('Invalid prediction or changed code')
    out.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,**axes,series=SERIES,names=names,ids=ids,fold=fold,pred=pred)
    issue = dict(study=860,plan=PLAN,key=key,code=code,sources=sources,context=CONTEXT,
                 rank=RANK,names=names,shape=pred.shape,inputs=lineage,files={packet.name:digest(packet)},
                 numpy=np.__version__,torch=str(torch.__version__),**notes)
    with receipt.open('x') as f:
        print(json.dumps(issue,indent=2,allow_nan=False),file=f)
    print(receipt.name,digest(receipt),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
