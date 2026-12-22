"""Study 787. Predict one 24-hour HaCaT response with 16 shared auxiliary clocks."""
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy
import torch
import xgboost

from scripts import systems_contact_response as contact
from scripts import systems_response_basis as basis
from scripts.systems_contact_response import PAIRS, OUTER, parents
from scripts.systems_promoters_issue import digest, guard, inventory, REPO, resources
from vhcell import systems_cis_dynamics as cis
from vhcell import systems_profile_shape as shape


PLAN = 'c3654aa80a1ec2e19bc68d9aa7d10d74cf66cad2af3cf5185a4b950fd94a8cbe'
SPLIT_PLAN = 'd48e5af53227e2a6db389ab268624755be25345bebb1d96a3317ac8f7ee1f6b1'
SOURCE = {**basis.SOURCE,'tf-contacts':contact.SOURCE['tf-contacts'],
          'direct':'d16bfe689f1061c98eb79c3cbe17d2dc354f79f08149ad5908b51c97afdc9df0'}
CODE = (*basis.CODE,'src/vhcell/systems_profile_shape.py','scripts/systems_hacat_predictions.py',
        'tests/test_systems_hacat_predictions.py')
SITES = ('Nanyang','Emory')
TARGET = 15
NOMINEE = '784.shape'
MODELS = {'747':cis,'749':contact.model,'776':basis.model,'784':shape}
BASE = cis.BASE+contact.model.BASE+basis.model.NEW+shape.NEW
REFITS = [tag+'.'+name for tag,m in MODELS.items() for name in m.NAMES]
HISTORY = REPO/'results/systems_cis_dynamics_comparisons.json.gz'


def roster():
    if digest(HISTORY)!='a0706b1212cad46a534712c23ac1426af0461cf360e4849655d4fe66134fac95':
        raise ValueError('Changed direct roster')
    history = json.loads(gzip.decompress(HISTORY.read_bytes()))
    names = history['names'][:102]+REFITS
    if history['direct']!=SOURCE['direct'] or len(set(names))!=len(names) or len(names)!=185:
        raise ValueError('Invalid predictor order')
    return names


NAMES = roster()


def stamp():
    return {k:digest(REPO/k) for k in CODE}


def insert(axes,train,old,packet,key):
    """The replaced series has exactly one clock. Preserve the other five time courses."""
    for k,v in axes.items():
        np.testing.assert_array_equal(packet[k],v)
    included = ~np.isin(axes['fold'],list(map(int,key)))
    if (not np.array_equal(included,train) or old.shape!=(len(train),17)
            or not np.isnan(old[~train]).all() or np.isinf(old).any()):
        raise ValueError('Unmasked auxiliary response')
    def target(name):
        v = packet[name]
        if (v.shape!=train.shape or not np.isnan(v[~train]).all() or np.isinf(v).any()
                or np.isfinite(v).sum()<2):
            raise ValueError('Unmasked or invalid target')
        return v
    y = old.copy()
    y[:,TARGET] = target('y')
    if key in PAIRS:
        return y,None
    calibration = y[train].copy()
    inner = target('calibration')
    if not np.array_equal(np.isnan(inner),np.isnan(y[:,TARGET])):
        raise ValueError('Changed calibration missingness')
    calibration[:,TARGET] = inner[train]
    return y,calibration


def checked(part,ids,shape):
    values = part['log2_change']
    if (not np.array_equal(part['ids'],ids) or values.shape!=shape
            or not np.isfinite(values).all()):
        raise ValueError('Incorrect chromosome partition or prediction axes')
    return values


def crossfit(fold,outer,parts):
    """Collect only each inner held group, rejecting the outer rows in every pair."""
    if set(parts)!=set(parents(outer)):
        raise ValueError('Incorrect inner fits')
    rows = np.flatnonzero(fold!=outer)
    out = np.empty((len(BASE),len(rows),17))
    for key,part in parts.items():
        ids = np.flatnonzero(np.isin(fold,list(map(int,key))))
        held = checked(part,ids,(len(BASE),len(ids),17))
        use = fold[ids]!=outer
        out[:,np.searchsorted(rows,ids[use])] = held[:,use]
    return dict(zip(BASE,out,strict=True))


def merge(fold,parts):
    if set(fold)!={0,1,2,3} or set(parts)!=set(OUTER):
        raise ValueError('Missing group')
    out = np.empty((len(REFITS),len(fold)))
    for key,part in parts.items():
        ids = np.flatnonzero(fold==int(key))
        out[:,ids] = checked(part,ids,(len(REFITS),len(ids)))
    return out


def calibrate(base,cross,y):
    estimates,weights,gaps = [],{},{}
    for tag,m in MODELS.items():
        if m is cis:
            info = {}
            pred,w = m.combine(base,cross,y,info)
        else:
            pred,w,info = m.combine(base,cross,y)
        weights.update({tag+'.'+k:v for k,v in w.items()})
        gaps.update({tag+'.'+k:v for k,v in info.items()})
        estimates.extend(pred[k][:,TARGET] for k in m.NAMES)
    return np.stack(estimates),weights,gaps

PREFIX = '2026-12-18-systems-'
INPUTS = ('metadata.npz','priors.npz','stability.npz','architecture.npz',
          'occupancy.npz','train{}.npz','context.npz','profiles.npz','contacts.npz')


def dependencies(key):
    if key=='join':
        return OUTER
    return parents(int(key)) if key in OUTER else []


def folder(home,key):
    return home/('issued' if key=='join' else 'fold'+key)


def inputs(dest,site,key):
    historical = [dest.parent/(PREFIX+k)/'issued'/name.format(key[0])
                  for k,name in zip([*basis.SOURCE,'tf-contacts'],INPUTS,strict=True)]
    new = dest.parent/(PREFIX+'hacat-split')/'issued'/(site+key+'.npz')
    return historical,new


def direct_path(dest):
    return dest.parent/(PREFIX+'cis-dynamics-test')/'scores/direct.npz'


def allowed(dest,site,key):
    if site not in SITES or key not in (*PAIRS,*OUTER,'join'):
        raise ValueError('Unregistered fit')
    allow = [dest/'plan.md',dest/'program.json',dest/'frozen.sha256']
    for k in [key,*dependencies(key)]:
        allow.extend(folder(dest/site,k)/f for f in ('predictions.npz','issued.json'))
    if key=='join':
        allow.append(direct_path(dest))
    else:
        historical,new = inputs(dest,site,key)
        for path in [*historical,new]:
            allow.extend([path,path.parent/'issued.json'])
    return allow


def read_fit(dest,site,key,pin):
    paths,new = inputs(dest,site,key)
    for path,source in zip(paths,[*basis.SOURCE,'tf-contacts'],strict=True):
        inventory(path.parent,SOURCE[source],[path.name])
    inventory(new.parent,pin,[new.name])
    release = json.loads((new.parent/'issued.json').read_bytes())
    if (release['study']!=786 or release['synthetic'] is not False or release['plan']!=SPLIT_PLAN
            or release['source']!=SOURCE['egf-folds']
            or release['locks']['787']!=digest(dest/'frozen.sha256')):
        raise ValueError('Unexpected training packet')
    axes,fold,blocks,train,old = basis.train_packet(paths[:-1],key)
    other,distal,mask,aux = contact.train_packet([*paths[:5],paths[-1],paths[5]],key)
    for k,v in axes.items():
        np.testing.assert_array_equal(other[k],v)
    np.testing.assert_equal(train,mask)
    np.testing.assert_equal(old,aux)
    if axes['series'][TARGET]!='GSE282654' or axes['minutes'][TARGET]!=1440:
        raise ValueError('Unexpected target clock')
    keys = dict(genes=axes['genes'],chromosome=axes['chromosome'],fold=fold)
    with np.load(new) as packet:
        y,calibration = insert(keys,train,old,packet,key)
    return keys,(*blocks,distal),train,y,calibration


def fit(blocks,train,y):
    local,attributes,profiles,distal = blocks
    start = time.monotonic()
    base = {}
    for tag,m in MODELS.items():
        print('Training',tag,round(time.monotonic()-start,1),flush=True)
        resources()
        args = {'747':(local,),'749':(distal,),'776':(local,attributes,profiles),
                '784':(local,profiles)}[tag]
        forecasts = m.fit(*args,y,train,guard=resources)
        if base.keys() & forecasts.keys():
            raise ValueError('Overlapping base estimates')
        base.update(forecasts)
    if set(base)!=set(BASE):
        raise ValueError('Incomplete training')
    return base


def direct(dest,axes):
    path = direct_path(dest)
    if digest(path)!=SOURCE['direct']:
        raise ValueError('Changed direct forecasts')
    with np.load(path) as f:
        for k,v in axes.items():
            np.testing.assert_array_equal(f[k],v)
        np.testing.assert_array_equal(f['names'],NAMES[:102])
        np.testing.assert_array_equal(np.flatnonzero(f['minutes']==1440),[13,15])
        estimates = f['log2_change']
    np.testing.assert_array_equal(estimates[:,:,13],estimates[:,:,15])
    return estimates[:,:,15].copy()


def restore(home,key,pin,signature):
    root = folder(home,key)
    path = inventory(root,pin,['predictions.npz'])['predictions.npz']
    note = json.loads((root/'issued.json').read_bytes())
    if note['key']!=key or any(note[k]!=v for k,v in signature.items()):
        raise ValueError('Mismatched site or fit')
    with np.load(path) as f:
        np.testing.assert_array_equal(f['names'],BASE if key in PAIRS else REFITS)
        return dict(f)

def execute(dest,site,key,split,pins):
    sys.addaudithook(guard(allowed(dest,site,key)))
    resources()
    code = stamp()
    if (digest(dest/'plan.md')!=PLAN or digest(REPO/'docs/repeat_systems_hacat_predictions_plan.md')!=PLAN
            or json.loads((dest/'program.json').read_bytes())!=code):
        raise ValueError('Unregistered plan or code')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    home = dest/site
    links = dict(zip(dependencies(key),pins,strict=True))
    signature = dict(study=787,plan=PLAN,code=code,site=site,source=SOURCE,split=split,nominee=NOMINEE)
    previous = {k:restore(home,k,pin,signature) for k,pin in links.items()}
    notes = {}
    if key=='join':
        axes = {k:previous['0'][k] for k in ('genes','chromosome','fold')}
    else:
        axes,blocks,train,y,calibration = read_fit(dest,site,key,split)
    for part in previous.values():
        for k,v in axes.items():
            np.testing.assert_array_equal(part[k],v)
    if key=='join':
        pred = np.concatenate((direct(dest,axes),merge(axes['fold'],previous)))
        names = NAMES
    else:
        base = fit(blocks,train,y)
        axes['ids'] = np.flatnonzero(~train)
        if key in PAIRS:
            names = BASE
            pred = np.stack([base[k] for k in BASE])
        else:
            resources()
            cross = crossfit(axes['fold'],int(key),previous)
            pred,weights,gaps = calibrate(base,cross,calibration)
            notes.update(weights=weights,optimality=gaps)
            names = REFITS
    if not np.isfinite(pred).all() or code!=stamp():
        raise ValueError('Invalid prediction or changed code')
    out = folder(home,key)
    out.mkdir(parents=True)
    with (out/'predictions.npz').open('xb') as f:
        np.savez_compressed(f,**axes,names=names,log2_change=pred)
    note = dict(**signature,**notes,key=key,inputs=links,names=names,shape=pred.shape,
                files={'predictions.npz':digest(out/'predictions.npz')},numpy=np.__version__,
                scipy=scipy.__version__,torch=str(torch.__version__),xgboost=xgboost.__version__)
    with (out/'issued.json').open('x') as f:
        json.dump(note,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
    print('issued.json',digest(out/'issued.json'),flush=True)


if __name__=='__main__':
    execute(Path(sys.argv[1]),*sys.argv[2:5],sys.argv[5:])
