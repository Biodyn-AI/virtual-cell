"""Study 871. Issue one isolated response context, outer fit or response-free join."""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
import torch

from scripts import systems_egf_rank as old
from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from vhcell import systems_egf_ontology as model


PLAN = '257e7868e9d0f99b09ba907bde7faa4cd527f5d3a3f73198bfe3744bd94dd8ea'
REFERENCE = '18ba14f593afd517e135ff55328e2734213823a0543cbff236469da9f81504f8'
NORMAL = old.programs.earlier.SOURCE['cell-profiles']
PROTO = 'docs/repeat_systems_egf_ontology_plan.md'
CODE = ('src/vhcell/systems_egf_ontology.py','scripts/systems_egf_ontology.py',
        'tests/test_systems_egf_ontology.py',*old.CODE)
STATIC = ('genes','chromosome','fold')
GRAPH = ('direct','process','regulation')


def stamp():
    return {f:digest(REPO/f) for f in CODE}


def examples(fold,outer,parts,labels,held,y):
    """Use only the opposite half of each double-exclusion context for training."""
    train = fold!=outer
    if (set(parts)!=set(old.parents(outer)) or set(labels)!=set(range(4))-{outer}
            or held.shape!=((~train).sum(),9,22) or not np.isnan(y[~train]).all()):
        raise ValueError('Wrong context partitions')
    x = np.full((len(y),9,22),np.nan,np.float32)
    x[~train] = held
    targets = y.copy()
    targets[:,8:] = np.nan
    for inner,packets in labels.items():
        key = ''.join(sorted(str(outer)+str(inner)))
        pair = parts[key]
        ids = pair['ids']
        if not np.array_equal(ids,np.flatnonzero(np.isin(fold,[outer,inner]))) or len(packets)!=3:
            raise ValueError('Wrong pair split')
        x[fold==inner] = pair['messages'][fold[ids]==inner]
        for j,packet in enumerate(packets,8):
            idx = np.flatnonzero((fold==inner)&np.isfinite(y[:,j]))
            if not np.array_equal(idx,packet['test']) or packet['y'].shape!=idx.shape:
                raise ValueError('Mislabeled inner responses')
            targets[idx,j] = packet['y']
    if not np.array_equal(np.isfinite(targets),np.isfinite(y)) or not np.isfinite(x).all():
        raise ValueError('Incomplete training panel')
    return x,targets


def merge(fold,parts):
    if set(parts)!=set(old.OUTER) or set(fold)!={0,1,2,3}:
        raise ValueError('Incomplete join')
    merged = np.full((len(model.NAMES),len(fold),3),np.nan)
    for key,part in parts.items():
        ids = np.flatnonzero(fold==int(key))
        if (not np.array_equal(ids,part['ids']) or part['pred'].shape!=(len(model.NAMES),len(ids),3)
                or not np.isfinite(part['pred']).all() or (abs(part['pred'])>1).any()):
            raise ValueError('Invalid outer predictions')
        merged[:,ids] = part['pred']
    return merged


def restore(dest,key,pin,code):
    folder = dest/('fold'+key)
    paired = key in old.PAIRS
    name = 'messages.npz' if paired else 'predictions.npz'
    path = inventory(folder,pin,[name])[name]
    note = json.loads((folder/'issued.json').read_bytes())
    if (note['study']!=871 or note['key']!=key or note['plan']!=PLAN or note['code']!=code
            or note['context']!=old.CONTEXT or note['rank']!=old.RANK or note['prior']!=REFERENCE
            or note['normal']!=NORMAL or sorted(note['inputs'])!=([] if paired else old.parents(int(key)))):
        raise ValueError('Different parent fit')
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_equal(f['series'],old.SERIES)
        p = dict(f)
    np.testing.assert_equal(p['ids'],np.flatnonzero(np.isin(p['fold'],list(map(int,key)))))
    if paired:
        v = p['messages']
        valid = v.shape==(len(p['ids']),9,22)
    else:
        np.testing.assert_equal(p['names'],model.NAMES)
        v = p['pred']
        valid = v.shape==(len(model.NAMES),len(p['ids']),3) and np.max(np.abs(v))<=1.
    if not valid or not np.isfinite(v).all() or list(v.shape)!=note['shape']:
        raise ValueError('Invalid parent')
    return p


def execute(dest,key,pins):
    joint,paired = key=='join',key in old.PAIRS
    if not joint and not paired and key not in old.OUTER:
        raise ValueError('Unregistered exclusion')
    before = old.OUTER if joint else ([] if paired else old.parents(int(key)))
    lineage = dict(zip(before,pins,strict=True))
    out = dest/('issued' if joint else 'fold'+key)
    receipt = out/'issued.json'
    packet = out/('messages.npz' if paired else 'predictions.npz')
    allow = [packet,receipt,dest/'program.sha256',dest/'repo'/PROTO]
    for parent in before:
        allow.extend(dest/('fold'+parent)/f for f in ('predictions.npz' if joint else 'messages.npz','issued.json'))
    if not joint:
        context = dest.parent/'2026-12-19-systems-egf-context/issued'
        rank = dest.parent/'2026-12-19-systems-egf-rank-folds/issued'
        maps = dest.parent/'2026-12-19-systems-gene-program-map/issued'
        mapfiles = [s+'.npz' for s in ('metadata',*GRAPH)]
        sources = old.programs.earlier.SOURCE
        roots = [dest.parent/('2026-12-18-systems-'+name)/'issued' for name in sources]
        files = ['metadata.npz','priors.npz','stability.npz','architecture.npz',
                 'occupancy.npz','train'+key[0]+'.npz','context.npz','profiles.npz']
        for folder,name in zip(roots,files,strict=True):
            allow.extend((folder/'issued.json',folder/name))
        allow.extend(maps/f for f in ('issued.json',*mapfiles))
        allow.extend((context/'issued.json',context/'profiles.npz',rank/'issued.json'))
        visible = old.layout(rank/'visible',key)
        allow.extend(visible)
        calibration = {}
        for pair in before:
            inner = pair.replace(key,'')
            calibration[int(inner)] = old.layout(rank/'calibration',key+'_'+inner)
            allow.extend(calibration[int(inner)])
    sys.addaudithook(guard(allow))
    resources()
    code = stamp()
    frozen = {s[66:]:s[:64] for s in (dest/'program.sha256').read_text().splitlines()}
    if frozen!={**code,PROTO:PLAN} or digest(REPO/PROTO)!=PLAN or digest(dest/'repo'/PROTO)!=PLAN:
        raise ValueError('Program changed')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parts = {k:restore(dest,k,pin,code) for k,pin in lineage.items()}
    names = () if paired else model.NAMES
    if joint:
        axes = {k:parts['0'][k] for k in STATIC}
        ids = np.arange(len(axes['fold']))
        result = merge(axes['fold'],parts)
    else:
        if digest(rank/'issued.json')!=old.RANK:
            raise ValueError('Different rank release')
        registered = json.loads((rank/'issued.json').read_bytes())

        def read(path):
            role = path.parent.parent.name
            if role not in ('visible','calibration') or digest(path)!=registered[role]['/'.join(path.parts[-2:])]:
                raise ValueError('Unrecognized response packet')
            with np.load(path,allow_pickle=False) as f:
                return dict(f)

        paths = [inventory(d,pin,[f])[f] for d,pin,f in zip(roots,sources.values(),files,strict=True)]
        meta,fold,(inputs,attrs,profiles),train,log2 = old.programs.earlier.train_packet(paths,key)
        del attrs
        axes = dict(genes=meta['genes'],chromosome=meta['chromosome'],fold=fold)
        ids = np.flatnonzero(~train)
        y = old.join_labels(fold,key,log2,list(map(read,visible)))
        del log2
        np.testing.assert_equal(meta['minutes'][old.COLUMNS],[15,40,90,180,300,1440,2880,1440])
        graph_files = inventory(maps,REFERENCE,mapfiles)
        with np.load(graph_files['metadata.npz'],allow_pickle=False) as f:
            np.testing.assert_equal(f['genes'],axes['genes'])
            width = len(f['process_ids'])
        layers = [sparse.load_npz(graph_files[k+'.npz']) for k in GRAPH]
        if width!=10166 or any(v.shape!=(19301,width) for v in layers):
            raise ValueError('Changed ontology layers')
        filename = inventory(context,old.CONTEXT,['profiles.npz'])['profiles.npz']
        with np.load(filename,allow_pickle=False) as f:
            np.testing.assert_equal(f['genes'],axes['genes'])
            column, = np.flatnonzero(f['line_names']=='MCF-10A')
            line = f['line']
        p = old.model.positions(line[:,column],train)
        blocks = old.programs.model.views(inputs,profiles,line,train)
        del inputs,profiles,line
        held = model.messages(layers,blocks,y,train)
        if paired:
            result = held
        else:
            labels = {j:list(map(read,paths)) for j,paths in calibration.items()}
            x,targets = examples(fold,int(key),parts,labels,held,y)
            estimates = []
            start = time.monotonic()
            for mode in names:
                resources()
                estimates.append(model.estimate(mode,blocks,p,x,targets,train))
                print('Fitted',mode,round(time.monotonic()-start,1),flush=True)
            result = np.stack(estimates)
    for part in parts.values():
        for k,v in axes.items():
            np.testing.assert_equal(part[k],v)
    if not np.isfinite(result).all() or code!=stamp():
        raise ValueError('Nonfinite output or changed code')
    fields = dict(messages=result) if paired else dict(names=names,pred=result)
    out.mkdir()
    with packet.open('xb') as f:
        np.savez_compressed(f,**axes,series=old.SERIES,ids=ids,**fields)
    issue = dict(study=871,plan=PLAN,key=key,code=code,context=old.CONTEXT,normal=NORMAL,
                 prior=REFERENCE,rank=old.RANK,names=names,shape=result.shape,inputs=lineage,
                 files={packet.name:digest(packet)},numpy=np.__version__,torch=str(torch.__version__))
    with receipt.open('x') as stream:
        print(json.dumps(issue,indent=2,allow_nan=False),file=stream)
    print(receipt.name,digest(receipt),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
