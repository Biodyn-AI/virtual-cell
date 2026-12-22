"""1028. Split timing from the order of movement and changes in cell shape."""
import json
from pathlib import Path
import sys
import numpy as np
import xgboost as xgb
from scripts import systems_division_axes as parent
from scripts import systems_division_renewal as b
from scripts import systems_division_transitions as steps
from scripts.systems_division_memory import store_npz
from scripts.systems_division_history import save
from scripts.repeat_live_observation import images

HOME = b.BASE/'2026-12-19-systems-division-paths'
PLAN = 'feab3445d11aef7e7ccdac50fa12b010f30fc8135277300b3c509afe08b4172b'
PRIOR = '353476cfecd67a660dd7964761da759b9a24903ac2e3d34911d79cf5f79ba9d4'
SCORES = '8844fdfc790f659e3d1b90a01be37b25841d14041562290d6d891bcf50c3b9b5'
MODES = ('unsigned','short','binary','anchor','direct_unsigned','direct_short',
         'direct_binary','direct','half','rotate','joint')
NAMES = tuple('paths_'+m for m in MODES)


def freeze(pin):
    b.require(__debug__ and xgb.__version__=='3.1.2','Check interpreter or XGBoost')
    b.checked(Path('docs/systems_division_paths_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    old = json.loads(b.checked(parent.HOME/'issued.json',PRIOR).read_text())
    assert old['prior']==parent.PRIOR
    return old


def increments(seq,mask):
    b.require(mask[:,:5].all() and not np.any(mask[:,1:] & ~mask[:,:-1]),'Noncontiguous history')
    # Stored newest first. Only the two endpoints of a valid step may contribute.
    delta = np.diff(seq[:,::-1].astype(float),axis=1)
    speed = np.hypot(delta[:,:,2],delta[:,:,3])
    return np.dstack((np.ones_like(speed),delta[:,:,:2],speed))*mask[:,1:][:,::-1,None]


def summary(dx,signed=True):
    # The prefix through i-1 counts each pair once. Symmetric products remove ordering.
    before = np.cumsum(dx,axis=1)-dx
    cross = before.transpose(0,2,1)@dx
    left,right = np.triu_indices(4,1)
    area = cross[:,left,right]+(-1 if signed else 1)*cross[:,right,left]
    return np.column_stack((dx.sum(1),np.abs(dx).sum(1),area))


def early(lag,site):
    return (lag>0)&(lag<=(1 if site=='Granada' else 2))


def compose(first,later):
    return first+(1.-first)*later


def sources(site):
    inputs = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    def panel(kind):
        rel = f'2026-12-14-division-live-history/{site}/{kind}.npz'
        return b.load(b.checked(b.BASE/rel,inputs[rel]))
    pilot,query = panel('pilot'),panel('query')
    name = f'history_{site}.npz'
    digest = b.manifest(steps.HISTORY/'SHA256SUMS',steps.SEQUENCE)[name]
    history = b.load(b.checked(steps.HISTORY/name,digest))
    assert set(query)=={'x','key','field'} and set(pilot)==set(query)|{'lag'}
    n = len(pilot['x'])
    assert n==history['train_n'] and len(query['x'])==b.SITES[site][0]
    for k in ('key','field'):
        np.testing.assert_equal(history[k],np.r_[pilot[k],query[k]])
    x = np.vstack([pilot['x'],query['x']])
    np.testing.assert_equal(history['hour'],x[:,0])
    np.testing.assert_equal(np.unique(x[:n,0]),np.arange(2,46.1,.5))
    np.testing.assert_equal(np.unique(x[n:,0]),np.arange(48,72,2))
    np.testing.assert_allclose(history['seq'][:,0,:2],x[:,15:17],atol=2.e-6,rtol=2.e-6)
    return x,pilot['lag'],dict(field=query['field'],key=query['key'],hour=x[n:,0],birth=x[n:,2]),history


def features(x,site,history):
    # Store signed and unsigned interactions once. Only one version enters each fit.
    out = np.empty((len(x),72),np.float32)
    out[:,:29] = x[:,1:]
    out[:,29:32] = np.eye(3)[list(b.SITES).index(site)]
    for start in range(0,len(x),8192):
        ix = slice(start,start+8192)
        dx = increments(history['seq'][ix],history['mask'][ix])
        for scale,block in enumerate((dx[:,-4:],dx)):
            col = 32+14*scale
            out[ix,col:col+14] = summary(block)
            out[ix,60+6*scale:66+6*scale] = summary(block,False)[:,8:]
    assert np.isfinite(out).all()
    return out


def column_ids(mode):
    if mode=='unsigned':
        return np.r_[:40,60:66,46:54,66:72]
    return np.arange(46 if mode=='short' else 60)


def anchor(site,packets,ids,events):
    # Every old forecast must describe exactly the visible cell at this clock.
    def selected(module,label):
        packet = b.load(b.checked(module.HOME/(site+'.npz'),packets[module]['sites'][site]['file']))
        for k,r in ids.items():
            np.testing.assert_equal(packet[k],r)
        np.testing.assert_equal(packet['names'],module.NAMES)
        return packet['pred'][:,list(module.NAMES).index(label)]
    small = (selected(parent,'axes_average')+selected(parent.parent,'robust_cool'))*.5
    large = selected(parent.parent.parent.parent.parent.parent,'maturity_early')
    return (512*small+events*large)/(512+events)


def prepare(prior):
    receipts = {parent:prior}
    module = parent
    for _ in range(5):
        old = json.loads(b.checked(module.parent.HOME/'issued.json',module.PRIOR).read_text())
        assert receipts[module]['prior']==module.PRIOR
        module = module.parent
        receipts[module] = old
    train,query,soon,events,anchors,indices = [],[],[],[],{},{}
    for site in b.SITES:
        x,lag,ids,history = sources(site)
        matrix = features(x,site,history)
        del history
        n = len(lag)
        anchors[site] = anchor(site,receipts,ids,((lag>0)&(x[:n,0]%2==0)).sum())
        indices[site] = ids
        train.append(matrix[:n])
        query.append(matrix[n:])
        soon.append(early(lag,site))
        events.append(lag>0)
        print(site,n,len(matrix)-n,flush=True)
    counts = np.array(list(map(len,train)))
    weights = np.repeat(np.sqrt(counts.max()/counts),counts)
    return np.vstack(train),np.vstack(query),np.concatenate(soon),np.concatenate(events),weights,anchors,indices


def estimate(matrix,query,soon,event,weights,mode,models):
    cols = column_ids(mode)
    def fit(tag,mask,y,seed):
        name = f'{mode}_{tag}.ubj'
        sample = xgb.QuantileDMatrix(matrix[np.ix_(mask,cols)],label=y[mask],
                                     weight=weights[mask],max_bin=128,nthread=2)
        cfg = dict(objective='binary:logistic',max_depth=6,min_child_weight=12,
                   learning_rate=.075,reg_lambda=4.,subsample=.85,colsample_bytree=.8,
                   seed=seed,tree_method='hist',max_bin=128,nthread=2)
        booster = xgb.train(cfg,sample,num_boost_round=140)
        with (HOME/name).open('xb') as stream:
            stream.write(booster.save_raw(raw_format='ubj'))
        models[name] = dict(file=b.digest(HOME/name),rows=int(mask.sum()),positives=int(y[mask].sum()))
        print(name,models[name],flush=True)
        return booster.inplace_predict(np.ascontiguousarray(query[:,cols])).astype(float)
    all_rows = np.ones(len(event),bool)
    if mode=='binary':
        return fit('any',all_rows,event,1030)
    return compose(fit('early',all_rows,soon,1028),fit('later',~soon,event,1029))


def predictions(anchor_risk,direct,ids):
    mix = lambda r:.65*anchor_risk+.35*r
    rotated = direct['joint'].copy()
    for ix in images(ids['field'],ids['hour']):
        rotated[ix] = np.roll(rotated[ix],1)
    mixed = {k:mix(p) for k,p in direct.items()}
    keys = ('unsigned','short','binary')
    return np.column_stack([*(mixed[k] for k in keys),anchor_risk,*(direct[k] for k in keys),
                            direct['joint'],.5*(anchor_risk+mixed['joint']),mix(rotated),mixed['joint']])


def issue(pin):
    prior = freeze(pin)
    *training,anchors,indices = prepare(prior)
    models,files = {},{}
    risks = {k:estimate(*training,k,models) for k in ('joint','binary','unsigned','short')}
    offset = 0
    for site,a in anchors.items():
        ids = indices[site]
        pred = predictions(a,{k:p[offset:offset+len(a)] for k,p in risks.items()},ids)
        assert pred.shape==(len(a),len(NAMES)) and ((0<=pred)&(pred<=1)).all()
        stamp = store_npz(HOME/(site+'.npz'),pred=pred,names=NAMES,**ids)
        files[site] = dict(file=stamp,queries=len(a))
        offset += len(a)
    assert offset==len(training[1])
    freeze(pin)
    note = dict(study=1028,sites=files,names=NAMES,lock=pin,prior=PRIOR,plan=PLAN,models=models)
    print('Issued',save(HOME/'issued.json',note),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
