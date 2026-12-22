"""Reproduce the 1077 fits and independently check inference and every score."""
from itertools import combinations
import json
import sys
import numpy as np
from scipy.special import expit,ndtri
from scripts import division1077 as m
from scripts import division1077_score as score
from scripts import systems_division_renewal_verify as check
from scripts.division1040_verify import shift,quantiles
from scripts.division1062_verify import forest
from scripts import systems_division_renewal as b

MODEL = '817972ca0caeec314d1a657249a4e214e31bcd943d620cab25ee7a84a396d1b5'
RELEASE = '012af17f7b3846c9e8b7123cc6c4cdb4e687e7957f9d27b11c8431a29c4f9658'
LOCK = '3d56a1edc7b0538d90f1a6e62d547ff5553193a734c2b4025524124395aa516d'
SCORES = '8de7d17d83d1f3d38bb52d5b95080a3294ffdaed9dcfc8102c903c6428622cfc'


def normal(x,n):
    result = []
    for col in x.T:
        keys,index = np.unique(col,return_inverse=True)
        counts = np.bincount(index[:n],minlength=len(keys))
        u = (np.cumsum(counts)-.5*counts+.5)/(n+1)
        result.append(ndtri(u)[index].clip(-4,4))
    return np.column_stack(result).astype(np.float32)


def infer(params,key,x,p):
    def layer(name,z):
        return z@params[key+name+'.weight'].astype(float).T+params[key+name+'.bias']
    z = x.astype(float)
    for k in ('features.0','features.2'):
        t = layer(k,z)
        z = t*expit(t)
    return layer('split',np.c_[z,p[:,None]*z])[:,0]


def check_fits(samples,aux,params):
    for mode in m.FITS:
        for skipped in (['Granada','Clemson20'] if mode=='other' else [None]):
            for seed in m.SEEDS:
                net,trace = m.train(samples,aux,mode,seed,skipped)
                prefix = f'{mode}_{skipped}_{seed}_'
                np.testing.assert_array_equal(params[prefix+'trace'],trace)
                for k,v in net.state_dict().items():
                    np.testing.assert_array_equal(params[prefix+k],v.numpy())
            print('Repeat fit',mode,skipped,flush=True)
    for s in samples.values():
        s['changes'] = {}
    for k,v in m.tree(samples).items():
        np.testing.assert_array_equal(params[k],v)


def forecasts(site,s,params,packet):
    n = s['n']
    pins = m.last.origin.source(site)
    prefix = '2026-12-14-division-live-history/'+site+'/'
    def read(key):
        path = prefix+key+'.npz'
        return b.load(check.pinned(b.BASE/path,pins[path]))
    pilot = read('pilot')
    keep = (pilot['x'][:,0]>=24)&(pilot['x'][:,0]%2==0)
    assert np.max(pilot['x'][keep,0])+2<=48
    np.testing.assert_equal(s['y'],pilot['lag'][keep]>0)
    train = pilot['x'][keep]
    del pilot
    query = read('query')
    np.testing.assert_equal(query['key'],packet['key'])
    raw = np.concatenate((train,query['x']))[:,np.r_[13:15,17:28,29]]
    np.testing.assert_equal(normal(raw,n),s['z'])
    np.testing.assert_equal((raw/m.SCALES).clip(-4,4).astype(np.float32),s['physical'])
    del query,raw
    z = s['z']
    x = np.hstack((z,s['phase'][:,None]*z))
    r = expit(s['offset'])
    center = (r*(1-r))@x[:n]/(r*(1-r)).sum()
    deltas = {'tree':forest(np.round(x[n:]-center,6),params)}
    del x
    for mode in m.FITS:
        skip = ('Granada' if site=='Granada' else 'Clemson20') if mode=='other' else None
        values = s['physical'] if mode=='physical' else z
        batches = []
        for j in range(n,len(values),4096):
            ix = slice(j,j+4096)
            batches.append(np.mean([infer(params,f'{mode}_{skip}_{seed}_',values[ix],s['phase'][ix])
                                    for seed in m.SEEDS],0))
        deltas[mode] = np.concatenate(batches)
    anchor = s['start']
    base = np.log(anchor/(1.-anchor))
    pred = {k:expit(base+.5*v.clip(-1.5,1.5)) for k,v in deltas.items()}
    pred['start'] = anchor
    pred['full'] = expit(base+deltas['joint'].clip(-1.5,1.5))
    pred['rotate'] = (anchor+shift(pred['joint']-anchor,packet)).clip(0,1)
    reconstructed = np.column_stack([pred[k] for k in ('no_alfi','shuffled','no_consistency','plain',
                                'other','tree','full','rotate','start','physical','joint')])
    err = np.max(abs(reconstructed-packet['pred']))
    assert err<2.e-6
    return float(err)


def schedule(n):
    if n<=7:
        return check.exact_counts(n)
    assert n==275
    return np.random.default_rng(876).multinomial(n,np.full(n,1./n),16384)/n,np.ones(16384,dtype=int)


def verify_row(row,values,own,n,freq):
    pre = n+1
    delta = values-own
    expected = [values[0],delta[0],*np.percentile(delta[1:pre],[0,100])]
    actual = [row['brier'],row['gain'],*row['omission']]
    if values[0]>0:
        expected.append(100*delta[0]/values[0])
        actual.append(row['pct'])
    else:
        assert row['pct'] is None
    zero = int(freq[values[pre:]<=0].sum())
    assert zero==row['undefined']
    checks = [('absolute',delta[pre:])]
    if zero:
        assert row['relative'] is None
    else:
        checks.append(('relative',100*delta[pre:]/values[pre:]))
    for key,vector in checks:
        expected.extend(quantiles(vector,freq).ravel())
        actual.extend(np.array([row[key][k] for k in ('95','975','99375')]).ravel())
    return float(np.max(abs(np.array(actual)-expected)))


def review(site,view,packet,lag,record,prior):
    key = site+'_'+view+'.npz'
    row = record['panels'][site][view]
    bank = b.load(check.pinned(score.PREV/key,prior['files'][key]))
    saved = b.load(check.pinned(score.OUT/key,record['files'][key]))
    prob = packet['pred']
    units,own,chance,new,use,_,_ = check.records(packet['field'],packet['hour'],lag,prob[:,:10],prob[:,10],view)
    n = len(units)
    assert (row['n'],row['events'],row['interruptions'],row['units'])==(
            len(use),int((lag[use]>0).sum()),int((lag[use]<0).sum()),n)
    for k,value in [('recordings',units),('trial',own),('chance',chance),('controls',new)]:
        np.testing.assert_allclose(value,saved[k],rtol=0.,atol=1.e-12)
    assert abs(own.mean()-row['nominee'])<1.e-12
    draws,mass = schedule(n)
    weights = np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1),draws])
    assert mass.sum()==row['draws']
    indices = np.flatnonzero(['+' not in k for k in bank['labels']])
    assert len(indices)==63
    singles = np.column_stack((bank['base_singles'],bank['extras'][:,indices],bank['candidate'],new[:,:10]))
    labels = bank['comparisons'][:548].tolist()+bank['labels'][indices].tolist()+['pairs1068']+m.NAMES[:-1]
    incoming = m.NAMES[:-1]+['+'.join(x) for x in combinations(m.NAMES[:-1],2)]
    np.testing.assert_array_equal(saved['screen'],incoming)
    base = weights@singles
    previous = weights@np.column_stack((bank['extras'],bank['candidate']))
    hist = np.minimum(bank['base_minima'],previous.min(1))
    add = weights@new
    expected = np.minimum(hist,add.min(1))
    all_points = np.r_[bank['base_points'],previous[0],add[0]]
    assert row['rivals']==len(all_points)==150741
    assert row['rank']==1+int((all_points<own.mean()).sum())
    assert abs(expected[0]-all_points.min())<1.e-12
    groups = dict(zip(labels,base.T,strict=True))
    groups.update(full=expected,history1068=hist,singles=base.min(1),public=base[:,24:26].min(1),
                  original=base[:,:26].min(1),controls=add.min(1),refits=add[:,[0,1,10]].min(1),
                  assignment=weights@chance)
    assert set(row['comparisons'])==set(groups) and set(row['screen'])==set(incoming)
    np.testing.assert_array_equal(saved['comparisons'],list(groups))
    lookup = {k:v[0] for k,v in groups.items()}
    lookup.update(zip(incoming,add[0],strict=True))
    earlier = prior['panels'][site][view]['comparisons']['full']
    lookup[earlier['winner']] = earlier['brier']
    candidate = weights@own
    gap = 0.
    for j,(k,values) in enumerate(groups.items()):
        comp = row['comparisons'][k]
        assert abs(lookup[comp['winner']]-values[0])<1.e-12
        if k in labels:
            assert comp['winner']==k
        gap = max(gap,verify_row(comp,values,candidate,n,mass))
        np.testing.assert_allclose((values-candidate)[1:n+1],saved['omissions'][:,j],rtol=0.,atol=1.e-12)
    for j,k in enumerate(incoming):
        gap = max(gap,verify_row(row['screen'][k],hist,add[:,j],n,mass))
        np.testing.assert_allclose((hist-add[:,j])[1:n+1],saved['screen_omissions'][:,j],rtol=0.,atol=1.e-12)
    assert gap<1.e-8
    print(site,view,gap,flush=True)
    return dict(comparisons=len(groups),screen=len(incoming),max_error=gap)


def verify(pin):
    m.freeze('review',pin)
    issued,prior = score.authenticate(MODEL,RELEASE,LOCK)
    record = json.loads(check.pinned(score.OUT/'scores.json',SCORES).read_text())
    assert record['issued']==RELEASE and record['prior']==score.SCORES
    params = b.load(check.pinned(m.HOME/'model.npz',issued['model']))
    samples,aux = m.load(),m.auxiliary()
    assert aux['stats']==issued['alfi']
    check_fits(samples,aux,params)
    panels = {}
    for site,s in samples.items():
        packet = m.packet(site,m.HOME,RELEASE)
        gap = forecasts(site,s,params,packet)
        lag = score.outcomes(site,packet)
        panels[site] = dict(forecast_error=gap)
        for tag in ('all','resolved'):
            panels[site][tag] = review(site,tag,packet,lag,record,prior)
    primary = [record['panels'][k]['all']['comparisons'] for k in ('Clemson20','Granada')]
    passed = all(c['full']['absolute']['99375'][0]>0 and c['full']['omission'][0]>0
                 and c['assignment']['absolute']['975'][0]>0 for c in primary)
    joint = passed and all(c[k]['absolute']['975'][0]>0 for c in primary
            for k in ['refits',*m.NAMES[:6],*m.NAMES[7:10]])
    assert passed==record['passed'] and joint==record['joint']
    output = dict(study=1077,scores=SCORES,review=pin,refits=16,tree=True,panels=panels,decisions=True)
    print(m.old.save(m.HOME/'verification.json',output),flush=True)


if __name__=='__main__':
    m.torch.set_num_threads(1)
    verify(sys.argv[1])
