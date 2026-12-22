"""Study 749. Issue one masked contact-response job or join four frozen forecasts."""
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
from vhcell import systems_contact_response as model

PLAN = '5456f2752486158f4623c9dac0ee2fedad7f1c2237cffa9f06af84cc8365b412'
SOURCE = {
    'atlas':'76e14ddd6fca9a825ed1c05b23a8cd18686de99632b64228cc871156573efd62',
    'chromatin':'77d53287034e18c69fcf8d0b0659283f0d71cc6e9d72c0634ecf5ac85878fc97',
    'stability':'6697dfcbed94151f7d601daaebbb566129aabdbda92ab8c16393999033c42574',
    'architecture':'1e921e3f69e4e3dd9ffb27e7ba87add21f6e9d7a7341002b75b78caba486350b',
    'tf-occupancy':'d4b45863b72ceb1640405fb9d3637d157e591427ff4b5dcd17d0f3653d54638c',
    'tf-contacts':'07694bd0b4fcacdf434e2040668e6ea4959cdec76b41e1f6592f6cfc29a2b6c1',
    'egf-folds':'5d86f767ad0642432a6d62757efdd946538506516ea78890056a5c5c5e7e36b8'}
CLOCKS = {'GSE69822':[15,40,90,180,300],'GSE33538':[30,60,120],'GSE53405':[20,40,60,120,240],
          'GSE152409':[1440,2880],'GSE282654':[1440],'GSE14987':[120]}
CODE = ('src/vhcell/systems_contact_response.py','scripts/systems_contact_response.py',
        'tests/test_systems_contact_response.py','tests/test_systems_contact_response_issue.py',
        'scripts/systems_polymerase_controls.py','scripts/systems_promoters_issue.py',
        'scripts/systems_proteostasis_issue.py','scripts/systems_cell_issue.py')
AXES = ('genes','chromosome','series','minutes')
PAIRS = ('01','02','03','12','13','23')
OUTER = ('0','1','2','3')


def stamp():
    return {k:digest(REPO/k) for k in CODE}


def parents(outer):
    return [s for s in PAIRS if str(outer) in s]


def split(y,fold,key):
    if (key not in (*PAIRS,*OUTER) or set(fold)!={0,1,2,3} or y.shape!=(len(fold),17)
            or not np.isnan(y[fold==int(key[0])]).all() or np.isinf(y).any()):
        raise ValueError('Unmasked response or incorrect assignment')
    train = ~np.isin(fold,list(map(int,key)))
    # Copy only the authorized training rows. Both chromosomes in a pair stay hidden.
    z = np.full(y.shape,np.nan)
    z[train] = y[train]
    return train,z


def checked(packet,key):
    v = packet[key]
    mask = packet['mask_'+key]
    if (v.shape!=(len(mask),len(packet['factors'])) or mask.dtype!=bool
            or not np.isfinite(v).all() or (v<0).any() or v[~mask].any()):
        raise ValueError('Invalid or unavailable contacts')
    return v


def design(m,c,s,a,local,distal,minutes,fold):
    for k in ('factor_index','factors','eligible','available','tss0','ensembl','transcript'):
        np.testing.assert_array_equal(local[k],distal[k])
    blocks = [m['basal'],m['span_bp'],m['delay_min'],s['rna_half_min'],a['features']]
    raw = np.column_stack(blocks+[c[k] for k in ('overlap_bp','core_bp','upstream_bp','peak_count','max_signal')])
    covariates = [np.nan_to_num(np.sign(raw)*np.log1p(abs(raw))),np.isfinite(raw)]
    for k in ('paired','upstream_paired','promoter'):
        v = checked(local,k)
        covariates.append(np.log1p(np.column_stack((local['mask_'+k],(v>0).sum(1),v.sum(1)))))
    def geometry(name):
        v = checked(distal,name)
        columns = [distal[k] for k in ('mask_'+name,'has_contact','loop_count','distal_count','merged_bp','merged_count')]
        return np.log1p(np.column_stack([*columns,(v>0).sum(1),v.sum(1)]))
    processing = np.where(np.isfinite(m['delay_min']),m['delay_min'],10.)
    half = np.where(np.isfinite(s['rna_half_min']),s['rna_half_min'],240.)
    return model.Inputs(np.column_stack(covariates),local['paired'],distal['paired'],distal['shifted_paired'],
                        distal['inclusive_paired'],geometry('paired'),geometry('shifted_paired'),
                        geometry('inclusive_paired'),processing,half,minutes,fold)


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
            or note['code']!=code or note['study']!=749):
        raise ValueError('Incorrect parent receipt')
    with np.load(path) as f:
        np.testing.assert_array_equal(f['names'],model.BASE if key in PAIRS else model.NAMES)
        return {k:f[k] for k in (*AXES,'ids','log2_change')}


def train_packet(paths,key):
    # Immediately mask the additional fold when generating calibration predictions.
    with np.load(paths[-1]) as f:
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
    for path in paths[:-1]:
        with np.load(path) as f:
            np.testing.assert_array_equal(f['genes'],axes['genes'])
            if 'chromosome' in f:
                np.testing.assert_array_equal(f['chromosome'],axes['chromosome'])
            blocks.append(dict(f))
    x = design(*blocks,axes['minutes'],fold)
    return axes,x,train,y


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
                              'occupancy.npz','contacts.npz','train'+key[0]+'.npz']
    allow = [packet,receipt,dest/'plan.md',dest/'program.json']
    for home,name in zip(roots,files,strict=True):
        allow.extend((home/'issued.json',home/name))
    for parent in before:
        allow.extend(dest/('fold'+parent)/f for f in ('predictions.npz','issued.json'))
    sys.addaudithook(guard(allow))
    resources()
    code = stamp()
    if (digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_contact_response_plan.md')!=PLAN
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
        axes,x,train,y = train_packet(paths,key)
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
        base = model.fit(x,y,train,guard=checkpoint)
        if previous:
            rows = [(k,p['ids'],p['log2_change']) for k,p in previous.items()]
            cross = crossfit(x.fold,int(key),rows)
            estimates,weights,gaps = model.combine(base,cross,y[train])
            notes.update(weights=weights,optimality=gaps,median=base['training_median'][0].tolist())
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
    issue = dict(study=749,plan=PLAN,key=key,code=code,source=SOURCE,names=names,
        shape=pred.shape,inputs=parents_by_key,files={packet.name:digest(packet)},
        numpy=np.__version__,torch=str(torch.__version__),scipy=scipy.__version__,
        xgboost=xgboost.__version__,**notes)
    with receipt.open('x') as f:
        print(json.dumps(issue,indent=2,allow_nan=False),file=f)
    print(receipt.name,digest(receipt),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]).resolve(),sys.argv[2],sys.argv[3:])
