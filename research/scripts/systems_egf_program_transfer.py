"""Study 869. Combine platform, process and covariance estimates under nested masks."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy import sparse
from scripts import systems_egf_covariance as previous

from scripts import systems_egf_rank as old
from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from vhcell import systems_egf_program_transfer as model

PLAN = 'f7d1a0441d72356c8a5e4f2b12ecad1776eccfd427b64de585cd2180439c8c9b'
REFERENCE = '90d86f00d89eafa1f0b1b6dada5f608611b027158195f45b97ca57bd5f30a136'
ARRAY = 'd3007fc9dcb0b35bfdc4a4d9b0998041669fa2372f73d29280cc9e8fa2086a24'
GO = '18ba14f593afd517e135ff55328e2734213823a0543cbff236469da9f81504f8'
LAYERS = ('direct.npz','process.npz','regulation.npz')
NORMAL = old.programs.earlier.SOURCE['cell-profiles']
PROTO = 'docs/repeat_systems_egf_program_transfer_plan.md'
CODE = ('src/vhcell/systems_egf_program_transfer.py','scripts/systems_egf_program_transfer.py',
        'tests/test_systems_egf_program_transfer.py',*previous.CODE)
BASE = previous.BASE+model.BASE


def stamp():
    return {f:digest(REPO/f) for f in CODE}


def calibration(fold,outer,parts,labels):
    rows,forecasts,truth = [],[],[]
    if set(labels)!=set(range(4))-{outer}:
        raise ValueError('Missing inner fit')
    for k,item in labels.items():
        key = ''.join(sorted(str(outer)+str(k)))
        part = parts[key]
        ids = item['test']
        if (not np.array_equal(part['ids'],np.flatnonzero(np.isin(fold,[outer,k])))
                or (np.diff(ids)<=0).any() or np.any(fold[ids]!=k)
                or item['y'].shape!=ids.shape or not len(ids)
                or part['pred'].shape!=(len(BASE),len(part['ids']),3)):
            raise ValueError('Mislabeled calibration rows')
        rows.append(ids)
        forecasts.append(part['pred'][:,np.searchsorted(part['ids'],ids)].transpose(1,0,2))
        truth.append(item['y'])
    return np.concatenate(rows),np.concatenate(forecasts),np.concatenate(truth)


def restore(dest,key,pin,code):
    folder = dest/('fold'+key)
    path = inventory(folder,pin,['predictions.npz'])['predictions.npz']
    note = json.loads((folder/'issued.json').read_bytes())
    if (note['study']!=869 or note['key']!=key or note['plan']!=PLAN or note['code']!=code
            or note['context']!=old.CONTEXT or note['rank']!=old.RANK or note['prior']!=REFERENCE
            or note['normal']!=NORMAL or note['array']!=ARRAY or note['go']!=GO):
        raise ValueError('Different parent fit')
    with np.load(path) as f:
        np.testing.assert_equal(f['names'],BASE if key in old.PAIRS else model.NAMES)
        np.testing.assert_equal(f['series'],old.SERIES)
        p = dict(f)
    np.testing.assert_equal(p['ids'],np.flatnonzero(np.isin(p['fold'],list(map(int,key)))))
    if (p['pred'].shape!=(len(p['names']),len(p['ids']),3)
            or not np.isfinite(p['pred']).all() or (np.abs(p['pred'])>1).any()):
        raise ValueError('Invalid parent forecasts')
    return p


def prior(folder,key):
    if digest(folder/'issued/issued.json')!=REFERENCE:
        raise ValueError('Unknown prior forecast')
    parent = json.loads((folder/'issued/issued.json').read_bytes())['inputs'][key[0]]
    if key in old.PAIRS:
        outer = folder/('fold'+key[0])/'issued.json'
        if digest(outer)!=parent:
            raise ValueError('Unverified inner calibration')
        parent = json.loads(outer.read_bytes())['inputs'][key]
    packet = previous.restore(folder,key,parent,previous.stamp())
    if key in old.PAIRS:
        return packet,packet['pred']
    first,base = previous.prior(folder.parent/'2026-12-19-systems-egf-rank',key)
    for k in ('genes','chromosome','fold','ids'):
        np.testing.assert_equal(packet[k],first[k])
    return packet,np.concatenate((base,packet['pred'][-len(previous.model.BASE):]))


def references(array,go,axes,train,position):
    path = inventory(array,ARRAY,['profiles.npz'])['profiles.npz']
    with np.load(path) as f:
        for k in ('genes','chromosome'):
            np.testing.assert_equal(f[k],axes[k])
        static = model.platform(dict(f),train,position)
    files = inventory(go,GO,['metadata.npz',*LAYERS])
    with np.load(files['metadata.npz']) as f:
        np.testing.assert_equal(f['genes'],axes['genes'])
    return static,[sparse.load_npz(files[k]) for k in LAYERS]


def execute(dest,key,pins):
    joint = key=='join'
    if key not in (*old.PAIRS,*old.OUTER,'join'):
        raise ValueError('Unknown split')
    before = old.OUTER if joint else (old.parents(int(key)) if key in old.OUTER else [])
    lineage = dict(zip(before,pins,strict=True))
    out = dest/('issued' if joint else 'fold'+key)
    packet,receipt = out/'predictions.npz',out/'issued.json'
    context = dest.parent/'2026-12-19-systems-egf-context/issued'
    normal = dest.parent/'2026-12-18-systems-cell-profiles/issued'
    rank = dest.parent/'2026-12-19-systems-egf-rank-folds/issued'
    earlier = dest.parent/'2026-12-19-systems-egf-rank'
    covariance = dest.parent/'2026-12-19-systems-egf-covariance'
    platform = dest.parent/'2026-12-19-systems-array-reference/issued'
    go = dest.parent/'2026-12-19-systems-gene-program-map/issued'
    allow = [packet,receipt,dest/'program.sha256',dest/'repo'/PROTO]
    for parent in before:
        allow.extend(dest/('fold'+parent)/f for f in ('predictions.npz','issued.json'))
    if not joint:
        for directory in (context,normal,platform):
            allow.extend((directory/'issued.json',directory/'profiles.npz'))
        allow.extend(go/name for name in ('issued.json','metadata.npz',*LAYERS))
        allow.append(rank/'issued.json')
        for folder in ([covariance,earlier] if before else [covariance]):
            allow.extend((folder/'issued/issued.json',folder/('fold'+key[0])/'issued.json',
                          folder/('fold'+key)/'issued.json',folder/('fold'+key)/'predictions.npz'))
        visible = old.layout(rank/'visible',key)
        allow.extend(visible)
        inner = {}
        for pair in before:
            k = pair.replace(key,'')
            inner[int(k)] = old.layout(rank/'calibration',key+'_'+k)
            allow.extend(inner[int(k)])
    sys.addaudithook(guard(allow))
    resources()
    code = stamp()
    frozen = {s[66:]:s[:64] for s in (dest/'program.sha256').read_text().splitlines()}
    if frozen!={**code,PROTO:PLAN} or digest(REPO/PROTO)!=PLAN or digest(dest/'repo'/PROTO)!=PLAN:
        raise ValueError('Program changed')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parts = {k:restore(dest,k,pin,code) for k,pin in lineage.items()}
    if joint:
        axes = {k:parts['0'][k] for k in ('genes','chromosome','fold')}
        names = model.NAMES
        ids = np.arange(len(axes['fold']))
        pred = np.full((len(names),len(ids),3),np.nan)
        for part in parts.values():
            pred[:,part['ids']] = part['pred']
    else:
        prior_packet,base = prior(covariance,key)
        axes = {k:prior_packet[k] for k in ('genes','chromosome','fold')}
        fold,ids = axes['fold'],prior_packet['ids']
        train = ~np.isin(fold,list(map(int,key)))
        if digest(rank/'issued.json')!=old.RANK:
            raise ValueError('Unknown rank registration')
        registered = json.loads((rank/'issued.json').read_bytes())
        def read(path):
            role = path.parent.parent.name
            if role not in ('visible','calibration') or digest(path)!=registered[role]['/'.join(path.parts[-2:])]:
                raise ValueError('Unregistered response packet')
            with np.load(path) as f:
                return dict(f)
        arrays = list(map(read,visible))
        y = old.join_labels(fold,key,np.full((len(fold),17),np.nan),arrays)[:,8:]
        views = []
        for folder,pin,fields in [(context,old.CONTEXT,['line']),(normal,NORMAL,['cell','tissue'])]:
            path = inventory(folder,pin,['profiles.npz'])['profiles.npz']
            with np.load(path) as f:
                np.testing.assert_equal(f['genes'],axes['genes'])
                if 'line' in fields:
                    column, = np.flatnonzero(f['line_names']=='MCF-10A')
                views.extend(f[k] for k in fields)
        start = time.monotonic()
        def checkpoint():
            print('Fit',key,round(time.monotonic()-start,1),flush=True)
            resources()
        position = model.cov.rank.positions(views[0][:,column],train)
        _,bio = model.cov.reference(views,train,column)
        del views,_
        static,maps = references(platform,go,axes,train,position)
        checkpoint()
        additions = model.estimate(static,maps,train,y)
        pred = np.concatenate((base,additions))
        names = BASE
        if before:
            combined = []
            for j in range(len(old.SERIES)):
                checkpoint()
                labels = {k:read(paths[j]) for k,paths in inner.items()}
                rows,x,labels_y = calibration(fold,int(key),parts,labels)
                np.testing.assert_equal(np.sort(rows),arrays[j]['train'])
                all_ids = np.r_[rows,ids]
                p = np.concatenate((x,pred.transpose(1,0,2)))
                result = model.combine(p,bio[all_ids],static[all_ids],train[all_ids],labels_y,j)
                combined.append(result)
            pred = np.concatenate((np.stack(combined,axis=2),additions))
            names = model.NAMES
    for part in parts.values():
        for k,v in axes.items():
            np.testing.assert_equal(part[k],v)
    if not np.isfinite(pred).all() or code!=stamp():
        raise ValueError('Invalid prediction or changed code')
    out.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,**axes,series=old.SERIES,names=names,ids=ids,pred=pred)
    issue = dict(study=869,plan=PLAN,key=key,code=code,context=old.CONTEXT,normal=NORMAL,array=ARRAY,go=GO,
                 prior=REFERENCE,rank=old.RANK,names=names,shape=pred.shape,inputs=lineage,
                 files={packet.name:digest(packet)},numpy=np.__version__,torch=str(torch.__version__))
    with receipt.open('x') as f:
        print(json.dumps(issue,indent=2,allow_nan=False),file=f)
    print(receipt.name,digest(receipt),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
