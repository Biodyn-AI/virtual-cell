"""1015 after scoring. Decision-level bounds and event-time attribution with known outcomes."""
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_countdown as m
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling

PLAN = 'eaa6a5d236d47314648ad39bbed0a8da6803584faa8bd5e1b993bf8263ac6dfa'
STATES = ('none','interrupted','first','second','third','fourth')


def minimum(y,bank):
    # For binary targets the closest endpoint is attainable by a single forecast.
    best = np.min((bank-y[:,None])**2,axis=1)
    projection = np.clip(y,bank.min(1),bank.max(1))
    np.testing.assert_allclose((y-projection)**2,best,rtol=0.,atol=1.e-14)
    return best


def menus(a,spatial,timing,y,raw):
    x,z = spatial[:,-1],timing[:,-1]
    bank = np.c_[a,x,z]
    signs = np.c_[bank,2*a-x,2*a-z].clip(0,1)
    width = np.maximum(abs(x-a),abs(z-a))
    losses = dict(pair=minimum(y,bank),signs=minimum(y,signs),
                  calibrated=minimum(y,np.c_[a,spatial,np.delete(timing,raw,axis=1)]),
                  all=minimum(y,np.c_[a,spatial,timing]))
    np.testing.assert_allclose(losses['signs'],np.maximum(0.,abs(y-a)-width)**2,atol=1.e-14)
    assert np.all(losses['pair']>=losses['calibrated']) and np.all(losses['calibrated']>=losses['all'])
    return losses,width


def bracket(passes):
    if passes(0.):
        return [0.,0.]
    lo = 0.
    for i in range(11):
        hi = float(2**i)
        if passes(hi):
            for _ in range(24):
                mid = .5*(lo+hi)
                if passes(mid):
                    hi = mid
                else:
                    lo = mid
            return [lo,hi]
        lo = hi
    return None


def aggregate(index):
    counts = np.bincount(index)
    assert counts.min()>0
    return lambda v: np.bincount(index,weights=v)/counts


def components(a,q,y,state,summary):
    change = (a-y)**2-(q-y)**2
    terms = np.stack([summary(change*(state==i)) for i in range(6)],axis=1)
    np.testing.assert_allclose(terms.sum(1),summary(change),rtol=0.,atol=1.e-13)
    return terms


def references(loss,weights):
    point = loss.mean(0).min()
    drop = (loss.sum(0)-loss).min(1)/(len(loss)-1)
    draws = np.concatenate([(weights[j:j+192]@loss).min(1) for j in range(0,len(weights),192)])
    return point,drop,draws


def contrast(error,ref,w,mass):
    mean,omit,draws = ref
    gains = omit-(error.sum()-error)/(len(error)-1)
    limits = sampling.limits(draws-w@error,mass)
    return dict(loss=float(error.mean()),gain=float(mean-error.mean()),absolute=limits,
                omission=[float(gains.min()),float(gains.max())],
                feasible=bool(min(mean-error.mean(),gains.min(),limits['99375'][0])>0))


def analyze(site,tag,field,lag,a,x,z,raw,scores):
    units,idx = np.unique(field,return_inverse=True)
    file = site+'_'+tag+'.npz'
    packet = b.load(b.checked(m.HOME/'assessment'/file,scores['files'][file]))
    np.testing.assert_equal(packet['units'],units)
    w,mass = sampling.draws(len(units))
    mean = aggregate(idx)
    y = (lag>0).astype(float)
    state = b.states(lag,2 if site=='Granada' else 4,'renewal')
    bound,width = menus(a,x,z,y,raw)
    prior = scores['panels'][site][tag]
    base = mean((y-z[:,-1])**2)
    np.testing.assert_allclose(base,packet['candidate'],rtol=0.,atol=1.e-13)
    ref = references(packet['loss'],w)
    same = contrast(base,ref,w,mass)
    saved = prior['comparisons']['full']
    for k in ('gain','omission'):
        np.testing.assert_allclose(same[k],saved[k],rtol=0.,atol=1.e-12)
    for k,pair in same['absolute'].items():
        np.testing.assert_allclose(pair,saved['absolute'][k],rtol=0.,atol=1.e-12)
    ref = tuple(np.minimum(old,new) for old,new in zip(ref,(base.mean(),(base.sum()-base)/(len(base)-1),w@base)))
    lookup = {name:contrast(mean(v),ref,w,mass) for name,v in bound.items()}
    terms = {}
    for name,q in [('start',a),('spatial',x[:,-1]),('timing',z[:,-1])]:
        estimate = contrast(mean((y-q)**2),ref,w,mass)
        before = prior['nominee'] if name=='timing' else prior['comparisons'][{'start':'transfer_joint','spatial':'boundary_joint'}[name]]['brier']
        np.testing.assert_allclose(estimate['loss'],before,rtol=0.,atol=1.e-13)
        lookup[name] = estimate
        if name=='start':
            continue
        contrib = components(a,q,y,state,mean)
        assert abs(contrib.mean(0).sum()-(lookup['start']['loss']-estimate['loss']))<1.e-13
        note = {}
        for j,label in enumerate(STATES):
            cells = state==j
            moves = (q-a)[cells]
            note[label] = dict(n=int(cells.sum()),gain=float(contrib[:,j].mean()),
                               absolute=sampling.limits(w@contrib[:,j],mass),
                               correct=int(np.sum(moves*(y[cells]-a[cells])>0)),
                               moved=int(np.sum(moves!=0)),
                               size=float(abs(moves).mean()) if len(moves) else None)
        terms[name] = note
    def best(k):
        return contrast(mean(np.maximum(0.,abs(y-a)-k*width)**2),ref,w,mass)
    interval = bracket(lambda k:best(k)['feasible'])
    if interval:
        assert not best(interval[0])['feasible'] and best(interval[1])['feasible']
        lookup['limit'] = best(interval[1])
    print(site,tag,interval,[k for k,v in lookup.items() if v['feasible']],flush=True)
    return dict(bounds=lookup,threshold=interval,events=terms,decisions=len(y),units=len(units))


def run(pin,lock):
    assert __debug__
    for rel,value in b.manifest(m.HOME/'reach.sha256',lock).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    b.checked(Path('docs/systems_division_countdown_reach_plan.md'),PLAN)
    scores = json.loads(b.checked(m.HOME/'assessment/scores.json',pin).read_text())
    models = [m,m.parent,m.parent.parent]
    notes = []
    receipt = scores['issued']
    for model in models:
        note = json.loads(b.checked(model.HOME/'issued.json',receipt).read_text())
        assert note['prior']==model.PRIOR
        notes.append(note)
        receipt = note['prior']
    outcomes = json.loads(b.previous('scored.json').read_text())['checks']
    panels = {}
    for site in b.SITES:
        sources = outcomes['history_'+site]['sources']
        [(path,digest)] = [(k,h) for k,h in sources.items() if k.endswith('/later.npz')]
        truth = b.load(b.checked(b.BASE/path,digest))
        lag = truth['lag']
        packets = [b.load(b.checked(model.HOME/(site+'.npz'),note['sites'][site]['file']))
                   for model,note in zip(models,notes)]
        for model,file in zip(models,packets):
            np.testing.assert_equal(file['names'],model.NAMES)
            for k in ('field','key'):
                np.testing.assert_equal(file[k],truth[k])
            np.testing.assert_equal(file['hour'],packets[0]['hour'])
        z,x,a = (packet['pred'] for packet in packets)
        raw = m.MODES.index('raw')
        panels[site] = {}
        for tag,use in [('all',slice(None)),('resolved',lag>=0)]:
            panels[site][tag] = analyze(site,tag,truth['field'][use],lag[use],a[use,-1],x[use],z[use],raw,scores)
    record = dict(study=1015,scores=pin,lock=lock,plan=PLAN,uses_answers=True,panels=panels)
    print('Saved',m.save(m.HOME/'reach.json',record),flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
