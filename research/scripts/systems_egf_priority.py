"""Study 873. One calibration per process using only matching historical exclusions."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from scripts import systems_egf_program_transfer as base
from scripts import systems_egf_rank as old
from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from vhcell import systems_egf_priority as model

PLAN = '093736ea8b809828d1362700d97501a8dadfb7ba2f5f39ea32bb790afe666da8'
REFERENCE = 'bfe4ff981a71df19a0c4c4739b95913f92bd3523582bcdf1cf70a25c1854d441'
PROTO = 'docs/repeat_systems_egf_priority_plan.md'
CODE = ('src/vhcell/systems_egf_priority.py','scripts/systems_egf_priority.py','tests/test_systems_egf_priority.py',*base.CODE)
NORMAL = base.NORMAL


def stamp():
    return {f:digest(REPO/f) for f in CODE}


def restore(dest,key,pin,code):
    folder = dest/('fold'+key)
    path = inventory(folder,pin,['predictions.npz'])['predictions.npz']
    note = json.loads((folder/'issued.json').read_bytes())
    if (note['study']!=873 or note['key']!=key or note['plan']!=PLAN or note['code']!=code
            or note['context']!=old.CONTEXT or note['rank']!=old.RANK or note['prior']!=REFERENCE
            or note['normal']!=NORMAL or note['array']!=base.ARRAY or note['go']!=base.GO):
        raise ValueError('Different parent fit')
    with np.load(path) as f:
        np.testing.assert_equal(f['names'],model.NAMES)
        np.testing.assert_equal(f['series'],old.SERIES)
        p = dict(f)
    np.testing.assert_equal(p['ids'],np.flatnonzero(p['fold']==int(key)))
    if (p['pred'].shape!=(len(model.NAMES),len(p['ids']),3)
            or not np.isfinite(p['pred']).all() or (np.abs(p['pred'])>1).any()):
        raise ValueError('Invalid parent forecasts')
    return p


def prior(folder,covariance,key):
    if digest(folder/'issued/issued.json')!=REFERENCE:
        raise ValueError('Invalid integrated packet')
    code = base.stamp()
    pin = json.loads((folder/'issued/issued.json').read_bytes())['inputs'][key]
    parent = base.restore(folder,key,pin,code)
    lineage = json.loads((folder/('fold'+key)/'issued.json').read_bytes())['inputs']
    if sorted(lineage)!=old.parents(int(key)):
        raise ValueError('Incorrect exclusions')
    parts = {k:base.restore(folder,k,v,code) for k,v in lineage.items()}
    packet,first = base.prior(covariance,key)
    axes = {k:parent[k] for k in ('genes','chromosome','fold')}
    for part in (packet,*parts.values()):
        for name,value in axes.items():
            np.testing.assert_equal(part[name],value)
    np.testing.assert_equal(parent['ids'],packet['ids'])
    raw = np.concatenate((first,parent['pred'][-len(base.model.BASE):]))
    return axes,packet['ids'],parts,raw


def execute(dest,key,pins):
    joint = key=='join'
    if key not in (*old.OUTER,'join'):
        raise ValueError('Unknown split')
    lineage = dict(zip(old.OUTER if joint else [],pins,strict=True))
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
    source = dest.parent/'2026-12-19-systems-egf-program-transfer'
    for parent in lineage:
        allow.extend(dest/('fold'+parent)/f for f in ('predictions.npz','issued.json'))
    if not joint:
        for directory in (context,normal,platform):
            allow.extend((directory/'issued.json',directory/'profiles.npz'))
        allow.extend(go/name for name in ('issued.json','metadata.npz',*base.LAYERS))
        allow.append(rank/'issued.json')
        for folder in (covariance,earlier,source):
            allow.extend((folder/'issued/issued.json',folder/('fold'+key)/'issued.json',
                          folder/('fold'+key)/'predictions.npz'))
        inner = {}
        for pair in old.parents(int(key)):
            allow.extend(source/('fold'+pair)/f for f in ('predictions.npz','issued.json'))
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
        axes,ids,parts,raw = prior(source,covariance,key)
        fold = axes['fold']
        train = fold!=int(key)
        if digest(rank/'issued.json')!=old.RANK:
            raise ValueError('Unknown rank registration')
        registered = json.loads((rank/'issued.json').read_bytes())
        def read(path):
            role = path.parent.parent.name
            if role not in ('visible','calibration') or digest(path)!=registered[role]['/'.join(path.parts[-2:])]:
                raise ValueError('Unregistered response packet')
            with np.load(path) as f:
                return dict(f)
        views = []
        for folder,pin,fields in [(context,old.CONTEXT,['line']),(normal,NORMAL,['cell','tissue'])]:
            path = inventory(folder,pin,['profiles.npz'])['profiles.npz']
            with np.load(path) as f:
                np.testing.assert_equal(f['genes'],axes['genes'])
                if 'line' in fields:
                    column, = np.flatnonzero(f['line_names']=='MCF-10A')
                views.extend(f[k] for k in fields)
        position = model.cov.rank.positions(views[0][:,column],train)
        _,bio = model.cov.reference(views,train,column)
        del views,_
        static,maps = base.references(platform,go,axes,train,position)
        counts = [np.log1p(m.getnnz(axis=1)) for m in maps]
        context = np.column_stack((bio,static,*counts))
        panels = []
        for j,series in enumerate(old.SERIES):
            resources()
            labels = {k:read(paths[j]) for k,paths in inner.items()}
            rows,x,y = base.calibration(fold,int(key),parts,labels)
            all_ids = np.r_[rows,ids]
            bank = np.concatenate((x,raw.transpose(1,0,2)))
            panels.append(model.predict(bank,context[all_ids],train[all_ids],fold[rows],y,j))
            print('Fitted',key,series,flush=True)
        pred = np.stack(panels,axis=2)
        names = model.NAMES
    for part in parts.values():
        for k,v in axes.items():
            np.testing.assert_equal(part[k],v)
    if not np.isfinite(pred).all() or code!=stamp():
        raise ValueError('Invalid prediction or changed code')
    out.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,**axes,series=old.SERIES,names=names,ids=ids,pred=pred)
    issue = dict(study=873,plan=PLAN,key=key,code=code,context=old.CONTEXT,normal=NORMAL,array=base.ARRAY,go=base.GO,
                 prior=REFERENCE,rank=old.RANK,names=names,shape=pred.shape,inputs=lineage,
                 files={packet.name:digest(packet)},numpy=np.__version__,torch=str(torch.__version__))
    with receipt.open('x') as f:
        print(json.dumps(issue,indent=2,allow_nan=False),file=f)
    print(receipt.name,digest(receipt),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
