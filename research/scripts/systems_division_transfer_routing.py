"""1010 audit. Exchange a whole projected history between recordings, keeping recipients fixed."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np
from scripts import systems_division_transfer as m
from scripts import systems_division_transfer_verify as review
from scripts import systems_division_renewal as b
from scripts import systems_division_renewal_score as sampling


def random_moments(a):
    n = len(a)
    center = a-a.mean(0)-a.mean(1)[:,None]+a.mean()
    sd = float(np.linalg.norm(center)/n/np.sqrt(n-1))
    mean = float(a.mean())
    if n<=7:
        values = np.array([a[np.arange(n),p].mean() for p in itertools.permutations(range(n))])
        np.testing.assert_allclose([values.mean(),values.std()],[mean,sd],rtol=0.,atol=1.e-13)
    return dict(mean=mean,sd=sd,own=float(np.diag(a).mean()))


def errors(pred,y,i):
    separate = np.mean((pred-y[:,None])**2,axis=0)
    others = (pred.sum(1)-pred[:,i])/(pred.shape[1]-1)
    return separate,float(np.mean((others-y)**2))


def assignments(site,packet,issued,environment,previous,prior):
    key = site+'.npz'
    env = b.load(b.checked(m.parent.parent.parent.parent.parent.HOME/key,environment['sites'][site]['file']))
    state,valid,x,unit,period = review.recheck(site,packet,issued,previous,env)
    profile = review.history(state,valid,packet['common'],'joint')
    base = prior['pred'][:,list(prior['names']).index('maturity_constant')]
    sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
    path,pin = [(name,h) for name,h in sources.items() if name.endswith('/later.npz')][0]
    truth = b.load(b.checked(b.BASE/path,pin))
    for k in ('key','field'):
        np.testing.assert_equal(packet[k],truth[k])
    lag = truth['lag']
    n = len(profile)
    matrices = {key:(np.empty((n,n)),np.empty(n)) for key in ('all','resolved')}
    for i in range(n):
        take = np.flatnonzero(unit==i)
        predictions = np.empty((len(take),n))
        for t in range(4):
            keep = period[take]==t
            ids = take[keep]
            a = base[ids,None]
            limit = np.minimum(a,1.-a)/4
            predictions[keep] = a+(.5*x[ids]@profile[:,t].T).clip(-limit,limit)
        np.testing.assert_allclose(predictions[:,i],packet['pred'][take,-1],atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(predictions[:,i-1],packet['pred'][take,6],atol=1.e-10,rtol=0.)
        for k,(loss,pool) in matrices.items():
            use = lag[take]>=0 if k=='resolved' else np.ones(len(take),bool)
            assert use.any()
            loss[i],pool[i] = errors(predictions[use],lag[take[use]]>0,i)
    return matrices


def gain(left,right,mass,n):
    values = left-right
    return dict(gain=float(values[0]),omitted=values[1:1+n].tolist(),
                intervals=sampling.limits(values[1+n:],mass))


def assess(folder,item,h,official,units,a,pool):
    with np.load(b.checked(folder/item,h)) as packet:
        labels = list(packet['labels'])
        np.testing.assert_equal(packet['units'],units)
        full = packet['loss']
        anchor = full[:,labels.index('maturity_constant')]
        own = a.diagonal()
        np.testing.assert_allclose(own,packet['candidate'],rtol=0.,atol=1.e-11)
        shift = full[:,labels.index('transfer_rotate')]
        np.testing.assert_allclose(a[np.arange(len(own)),np.arange(len(own))-1],shift,rtol=0.,atol=1.e-11)
    assert len(labels)==101025
    n = len(own)
    draws,mass = sampling.draws(n)
    w = np.vstack((np.ones(n)/n,(1.-np.eye(n))/(n-1),draws))
    best = np.concatenate([(w[i:i+192]@full).min(1) for i in range(0,len(w),192)])
    history = w@own
    other = w@((a.sum(1)-own)/(n-1))
    controls = {'mean_other_loss':other,'mean_other_prediction':w@pool,'best_common':(w@a).min(1)}
    comparisons = {key:gain(value,history,mass,n) for key,value in controls.items()}
    minima = a.min(1)
    prospects = dict(own=history,anchor=w@anchor,oracle=w@minima,
                     oracle_or_anchor=w@np.minimum(minima,anchor))
    bounds = {key:gain(best,v,mass,n) for key,v in prospects.items()}
    check = official['comparisons']['full']
    np.testing.assert_allclose([bounds['own']['gain'],anchor.mean()],
                               [check['gain'],official['comparisons']['maturity_constant']['brier']],
                               atol=1.e-11,rtol=0.)
    for level,x in bounds['own']['intervals'].items():
        np.testing.assert_allclose(x,check['absolute'][level],atol=1.e-11,rtol=0.)
    np.testing.assert_allclose([min(bounds['own']['omitted']),max(bounds['own']['omitted'])],
                               check['omission'],atol=1.e-11,rtol=0.)
    assert np.all(prospects['oracle_or_anchor']<=np.minimum(history,prospects['oracle'])+1.e-14)
    return dict(n=n,permutation=random_moments(a),own_better=int(np.sum(own<(a.sum(1)-own)/(n-1))),
                effects=comparisons,full=bounds)


def run(scores,pin):
    assert __debug__
    for rel,value in b.manifest(m.HOME/'routing.sha256',pin).items():
        b.checked(m.HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    folder = m.HOME/'assessment'
    record = json.loads(b.checked(folder/'scores.json',scores).read_bytes())
    issued = json.loads(b.checked(m.HOME/'issued.json',record['issued']).read_bytes())
    mature = m.freeze(issued['lock'])
    attention = m.parent.freeze(mature['lock'])
    analogue = m.parent.parent.freeze(attention['lock'])
    _,(environment,previous) = m.parent.parent.parent.freeze(analogue['lock'])
    checks = {}
    for site,entry in issued['sites'].items():
        name = site+'.npz'
        packet = b.load(b.checked(m.HOME/name,entry['file']))
        prior = b.load(b.checked(m.parent.HOME/name,mature['sites'][site]['file']))
        tables = assignments(site,packet,entry,environment,previous,prior)
        checks[site] = {}
        for tag,(a,pool) in tables.items():
            item = site+'_'+tag+'.npz'
            panel = assess(folder,item,record['files'][item],record['panels'][site][tag],packet['units'],a,pool)
            panel['file'] = m.store_npz(m.HOME/('routing_'+item),loss=a,pooled=pool,units=packet['units'])
            checks[site][tag] = panel
            print(site,tag,panel['own_better'],panel['full']['oracle_or_anchor']['intervals']['99375'],flush=True)
    metadata = dict(study=1010,scores=scores,lock=pin,panels=checks)
    print('Routing',m.save(m.HOME/'routing.json',metadata))


if __name__=='__main__':
    run(*sys.argv[1:])
