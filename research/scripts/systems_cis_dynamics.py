"""Study 747. Disjoint chromosome pairs for calibration, single groups for prediction."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from scripts.systems_polymerase_controls import folds
from scripts.systems_decay_inference import write
from vhcell import systems_cis_dynamics as model

PLAN = '7b8b0d6d483a09f7167b9e9477c3261e063624e33ab1da50d9de45aa39c2313a'
SOURCE = {'atlas':'76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62',
          'chromatin':'77d53287034e18c69fcf8d0b0659283f0d71cc6e9d72c0634ecf5ac85878fc97',
          'stability':'6697dfcbed94151f7d601daaebbb566129aabdbda92ab8c16393999033c42574',
          'architecture':'1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b',
          'tf-occupancy':'d4b45863b72ceb1640405fb9d3637d157e591427ff4b5dcd17d0f3653d54638c',
          'egf-folds':'5d86f767ad0642432a6d62757efdd946538506516ea78890056a5c5c5e7e36b8'}
CODE = ('src/vhcell/systems_cis_dynamics.py','scripts/systems_cis_dynamics.py',
        'tests/test_systems_cis_dynamics.py','tests/test_systems_cis_dynamics_issue.py',
        'scripts/systems_polymerase_controls.py','scripts/systems_promoters_issue.py',
        'scripts/systems_proteostasis_issue.py','scripts/systems_decay_inference.py')
PAIRS = ('01','02','03','12','13','23')


def stamp():
    return {k:digest(REPO/k) for k in CODE}


def parents(fold):
    return [s for s in PAIRS if str(fold) in s]


def design(m,c,s,a,b,series,minutes):
    blocks = [m['basal'],m['span_bp'],m['delay_min'],s['rna_half_min'],a['features']]
    blocks.extend(c[k] for k in ('overlap_bp','core_bp','upstream_bp','peak_count','max_signal'))
    raw = np.column_stack(blocks)
    maps = []
    summary = []
    for k in ('paired','upstream_paired','promoter'):
        counts = b[k]
        binary = (counts>0).astype(float)
        mask = b['mask_'+k]
        if (counts[~mask]!=0).any():
            raise ValueError('Link on unavailable channel')
        maps.append(binary)
        summary.extend((mask,binary.sum(1),counts.sum(1)))
    general = np.column_stack((np.nan_to_num(np.sign(raw)*np.log1p(abs(raw))),
                               np.isfinite(raw),np.log1p(np.column_stack(summary))))
    processing = np.where(np.isfinite(m['delay_min']),m['delay_min'],10.)
    half = np.where(np.isfinite(s['rna_half_min']),s['rna_half_min'],240.)
    return model.Inputs(general,*maps,processing,half,series,minutes)


def split(y,fold,excluded):
    if (y.shape!=(len(fold),17) or np.any(np.isfinite(y[fold==excluded[0]]))
            or np.isinf(y).any() or set(fold)!={0,1,2,3}):
        raise ValueError('Unmasked input or invalid split')
    return ~np.isin(fold,excluded),model.masked(y,fold,excluded)


def crossfit(fold,outer,parts):
    """Cover the three calibration groups once. Never expose an outer target."""
    expected = set(parents(outer))
    out = np.empty((len(model.BASE),len(fold),17))
    covered = np.zeros(len(fold),int)
    for pair,ids,v in parts:
        key = ''.join(str(s) for s in sorted(pair))
        if (key not in expected or v.shape!=(len(model.BASE),len(ids),17)
                or not np.isfinite(v).all() or not np.array_equal(ids,np.flatnonzero(np.isin(fold,pair)))):
            raise ValueError('Wrong inner forecast')
        expected.remove(key)
        used = fold[ids]!=outer
        out[:,ids[used]] = v[:,used]
        covered[ids[used]] += 1
    if expected or not np.array_equal(covered,fold!=outer):
        raise ValueError('Missing inner forecasts')
    return dict(zip(model.BASE,out[:,fold!=outer],strict=True))


def merge(fold,parts):
    out = np.empty((len(model.NAMES),len(fold),17))
    if len(parts)!=4 or set(fold)!={0,1,2,3}:
        raise ValueError('Missing forecast group')
    for k,(ids,v) in enumerate(parts):
        if (not np.array_equal(ids,np.flatnonzero(fold==k))
                or v.shape!=(len(model.NAMES),len(ids),17) or not np.isfinite(v).all()):
            raise ValueError('Invalid forecast')
        out[:,ids] = v
    return out


def restore(dest,key,pin,code):
    folder = dest/('fold'+key)
    file = inventory(folder,pin,['predictions.npz'])['predictions.npz']
    note = json.loads((folder/'issued.json').read_bytes())
    if (note['source']!=SOURCE or note['key']!=key or note['plan']!=PLAN
            or note['code']!=code or note['study']!=747):
        raise ValueError('Unrecognized release')
    with np.load(file) as f:
        np.testing.assert_equal(f['names'],model.BASE if key in PAIRS else model.NAMES)
        return {k:f[k] for k in ('ids','log2_change','genes','chromosome','series','minutes')}


def execute(dest,key,pins):
    joint = key=='join'
    if joint:
        inputs,files = [],[]
        before = list('0123')
    else:
        if key not in (*PAIRS,'0','1','2','3'):
            raise ValueError('Wrong key')
        inputs = [dest.parent/('2026-12-18-systems-'+name)/'issued' for name in SOURCE]
        files = ['metadata.npz','priors.npz','stability.npz','architecture.npz','occupancy.npz',
                 'train'+key[0]+'.npz']
        before = [] if key in PAIRS else parents(int(key))
    folders = [dest/('fold'+s) for s in before]
    out = dest/('issued' if joint else 'fold'+key)
    packet,receipt = out/'predictions.npz',out/'issued.json'
    sys.addaudithook(guard([packet,receipt,dest/'plan.md',dest/'program.json',
            *(d/'issued.json' for d in inputs),*(d/f for d,f in zip(inputs,files,strict=True)),
            *(d/f for d in folders for f in ('predictions.npz','issued.json'))]))
    code = stamp()
    if digest(dest/'plan.md')!=PLAN or json.loads((dest/'program.json').read_bytes())!=code:
        raise ValueError('Changed issuer')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    resources()
    previous = {s:restore(dest,s,pin,code) for s,pin in zip(before,pins,strict=True)}
    info = {}
    if joint:
        names = model.NAMES
        axes = {k:previous['0'][k] for k in ('genes','chromosome','series','minutes')}
        for r in previous.values():
            for n,v in axes.items():
                np.testing.assert_equal(r[n],v)
        f = folds(axes['chromosome'])
        pred = merge(f,[(r['ids'],r['log2_change']) for r in previous.values()])
        axes['fold'] = f
        info['nominee'] = 'cis'
    else:
        paths = [inventory(d,pin,[f])[f] for d,pin,f in zip(inputs,SOURCE.values(),files,strict=True)]
        blocks = []
        for path in paths:
            with np.load(path) as archive:
                blocks.append(dict(archive))
        target = blocks.pop()
        axes = {k:target[k] for k in ('genes','chromosome','series','minutes')}
        for block in blocks:
            np.testing.assert_equal(block['genes'],axes['genes'])
            if 'chromosome' in block:
                np.testing.assert_equal(block['chromosome'],axes['chromosome'])
        if len(set(axes['genes']))!=19301 or len(axes['series'])!=17:
            raise ValueError('Coding axis or clock set changed')
        f = target['fold']
        np.testing.assert_equal(f,folds(axes['chromosome']))
        train,y = split(target['log2_change'],f,tuple(map(int,key)))
        x = design(*blocks,axes['series'],axes['minutes'])
        del target,blocks
        start = time.monotonic()
        calls = 0
        def checkpoint():
            nonlocal calls
            calls += 1
            if calls<=12 or calls%6==0:
                print('Training',key,calls,round(time.monotonic()-start,1),flush=True)
                resources()
        base = model.fit(x,y,train,guard=checkpoint)
        if previous:
            for r in previous.values():
                for n,v in axes.items():
                    np.testing.assert_equal(r[n],v)
            parts = [(tuple(map(int,s)),r['ids'],r['log2_change']) for s,r in previous.items()]
            cross = crossfit(f,int(key),parts)
            info['calibration'] = {}
            estimates,weights = model.combine(base,cross,y[train],info['calibration'])
            names = model.NAMES
            info['weights'] = weights
        else:
            estimates,names = base,model.BASE
        pred = np.stack([estimates[n] for n in names])
        axes['ids'] = np.flatnonzero(~train)
    if not np.isfinite(pred).all() or stamp()!=code:
        raise ValueError('Model or output error')
    out.mkdir()
    with packet.open('xb') as stream:
        np.savez_compressed(stream,**axes,names=names,log2_change=pred)
    write(receipt,dict(study=747,plan=PLAN,key=key,code=code,source=SOURCE,names=names,
        shape=pred.shape,inputs=dict(zip(before,pins,strict=True)),files={packet.name:digest(packet)},
        numpy=np.__version__,torch=torch.__version__,**info))


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
