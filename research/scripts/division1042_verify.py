"""1042. Replay timing gradients, correction transfers and all recording draws."""
import json
import sys
import numpy as np
from scipy.special import expit
from scripts import division1042 as m
from scripts import division1042_score as scoring
from scripts import division1040_verify as old
from scripts.division1040_verify import quantiles
from scripts import systems_division_renewal_verify as check
from scripts import systems_division_renewal as b

MODES = ('reassigned','linear','older','zero','joint')
NAMES = ['crossover1042_'+k for k in ('reassigned','start','linear','older','zero',
                                      'plain','full','rotate')]+['crossover1042']


def features(x,center,index,mode):
    terms = []
    for k in range(4):
        a,b = (2*expit(x[:,k])-1).T
        terms.extend((a,b,a**2,a*b,b**2))
    basis = np.column_stack(terms)-center
    if mode=='older':
        basis[:,:5] = 0.
    if mode=='linear':
        basis[:,np.arange(20)%5>=2] = 0.
    return np.kron(np.r_[1.,np.eye(3)[index]/2],basis)


def replay(issued):
    fit = b.load(check.pinned(m.HOME/'model.npz',issued['model']))
    assert tuple(fit)==MODES and issued['names']==NAMES
    earlier = json.loads(check.pinned(m.old.HOME/'issued.json',m.ISSUED).read_bytes())
    prior = json.loads(check.pinned(m.old.PILOT/'issued.json',m.old.PRIOR).read_bytes())
    anchor = json.loads(check.pinned(m.old.PATHS/'issued.json',m.old.ANCHOR).read_bytes())
    beta = b.load(check.pinned(m.old.HOME/'model.npz',earlier['model']))['joint']
    largest = max(r['pilot'] for r in prior['sites'].values())
    gradients = {k:16*v for k,v in fit.items()}
    report = {}
    for i,site in enumerate(('Clemson20','Granada','Clemson10')):
        ref = prior['sites'][site]
        saved = issued['sites'][site]
        source = b.load(check.pinned(m.old.PILOT/(site+'_measurements.npz'),ref['measurements']))
        start = b.load(check.pinned(m.old.PATHS/(site+'.npz'),anchor['sites'][site]['file']))
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),saved['file']))
        for key in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[key],start[key])
        np.testing.assert_equal(packet['names'],NAMES)
        p0 = start['pred'][:,3].clip(1.e-5,.99999)
        assert start['names'][3]=='paths_anchor'
        n = len(source['target'])
        assert n==ref['pilot']==saved['pilot'] and len(p0)==ref['queries']==saved['queries']
        values = source['matrix'].astype(float)
        assert np.all(values[:,2:12:3]==1)
        x = np.stack([values[:,k:12:3] for k in (0,1)],axis=2)
        scales = np.quantile(abs(x[:n].reshape(-1,2)),.5,axis=0)/.67449
        x /= np.clip(scales,.125,1.5)
        p = expit(4*values[:,-1])
        odds = np.r_[4*values[:n,-1],np.log(p0/(1-p0))]
        prior_change = np.concatenate([old.columns(x[ix],p[ix],i,'joint')@beta
                                       for ix in np.array_split(np.arange(len(x)),len(x)//3072+1)])
        logits = odds+.7*prior_change.clip(-1.5,1.5)
        base = logits[n:]
        j = np.flatnonzero(source['target'][:,1]==1)
        after = source['link'][j]
        assert len(j)==saved['pairs'] and min(after)>=0
        assert np.all(source['target'][j,0]==0) and np.all(source['target'][after,0]==1)
        weight = expit(logits[:n])*(1.-expit(logits[:n]))
        center = np.average(features(x[:n],0.,i,'joint')[:,:20],axis=0,weights=weight)
        probabilities = []
        for mode,coef in fit.items():
            first = np.r_[j[-1],j[:-1]] if mode=='reassigned' else j
            z = features(x[after],center,i,mode)-features(x[first],center,i,mode)
            q = .5 if mode=='zero' else expit(logits[after]-logits[first])
            residual = q-1.+q*(1-q)*(z@coef)
            gradients[mode] += np.sqrt(largest/n)*(residual@z)
            updates = [features(x[ix],center,i,mode)@coef
                       for ix in np.array_split(np.arange(n,len(x)),1+len(p0)//3072)]
            dx = np.clip(np.concatenate(updates),-1.5,1.5)
            probabilities.append(expit(base+.35*dx))
        joint = probabilities.pop()
        rotated = (expit(base)+old.shift(joint-expit(base),packet)).clip(0,1)
        rebuilt = np.column_stack([probabilities[0],expit(base),*probabilities[1:],
                                   expit(odds[n:]+.35*dx),expit(base+dx),rotated,joint])
        error = float(abs(rebuilt-packet['pred']).max())
        assert error<1.e-12
        report[site] = dict(forecast_error=error)
        print('Replayed',site,error,flush=True)
    gaps = {k:float(abs(v).max()) for k,v in gradients.items()}
    assert max(gaps.values())<1.e-8
    return report,gaps


def reduce(draws,old,added,chance):
    table = np.empty((len(draws),574))
    for k in range(0,len(draws),80):
        section = slice(k,k+80)
        w = draws[section].T
        a,c = old.T@w,added.T@w
        singles = np.vstack((a[:548],c[:9],c[37:46]))
        history = np.minimum(a.min(0),c[:38].min(0))
        controls = c[38:].min(0)
        table[section] = np.vstack((singles,np.minimum(controls,history),history,singles.min(0),
                                    a[24:26].min(0),a[:26].min(0),controls,c[[38,39,46]].min(0),chance@w)).T
    return table


def review(site,tag,packet,lag,previous,earlier,score):
    name = site+'_'+tag+'.npz'
    saved = b.load(check.pinned(scoring.OUT/name,score['files'][name]))
    info = score['panels'][site][tag]
    fields,hours,p = (packet[k] for k in ('field','hour','pred'))
    units,own,chance,loss,use,idx,count = check.records(fields,hours,lag,p[:,:-1],p[:,-1],tag)
    n = len(units)
    assert len(use)==info['n'] and n==info['units']
    assert (lag[use]>0).sum()==info['events'] and (lag[use]<0).sum()==info['interruptions']
    with np.load(check.pinned(scoring.PREV/'assessment'/name,previous['files'][name])) as f:
        np.testing.assert_equal(f['units'],units)
        old = f['loss']
        labels = f['labels'].tolist()
    with np.load(check.pinned(scoring.previous.OUT/name,earlier['files'][name])) as f:
        np.testing.assert_equal(f['units'],units)
        added = np.column_stack([f['extras'],f['candidate'],loss])
        past = f['labels'].tolist()
    anchor = p[:,1]
    np.testing.assert_equal(saved['units'],units)
    controls = NAMES[:-1]
    extra_names = past+['transition1040',*controls]+[a+'+'+c for i,a in enumerate(controls) for c in controls[i+1:]]
    np.testing.assert_equal(saved['labels'],extra_names)
    record_gap = max(float(abs(saved[k]-v).max()) for k,v in [('candidate',own),('chance',chance),('extras',added)])
    assert record_gap<2.e-12
    gains = (anchor[use]-p[use,-1])*(anchor[use]+p[use,-1]-2*(lag[use]>0))
    groups = 2*packet['birth'][use]+(lag[use]>0)
    parts = np.column_stack([np.bincount(idx,weights=gains*(groups==j))/count for j in range(4)])
    np.testing.assert_allclose(parts,info['birth_event_parts'],atol=1.e-13,rtol=0.)
    assert n in (6,7,275)
    if n==275:
        draws = np.random.default_rng(876).multinomial(n,np.full(n,1/n),size=16384)/n
        mass = np.ones(16384,dtype=int)
    else:
        draws,mass = check.exact_counts(n)
    assert mass.sum()==info['draws']
    weights = np.vstack([np.ones(n)/n,(1.-np.eye(n))/(n-1),draws])
    table = reduce(weights,old,added,chance)
    point = np.r_[old.mean(0),added.mean(0)]
    keys = labels[:548]+extra_names[:9]+extra_names[37:46]+['full','history1040','singles','public','original',
                                          'controls','refits','assignment']
    np.testing.assert_equal(saved['comparisons'],keys)
    assert len(point)==info['rivals']==150500 and list(info['comparisons'])==keys
    assert 1+(point<own.mean()-1.e-14).sum()==info['rank'] and not info['ties']
    by_name = dict(zip(labels+extra_names,point,strict=True))
    by_name['assignment'] = chance.mean()
    gain = table-(weights@own)[:,None]
    np.testing.assert_allclose(gain[1:n+1],saved['omissions'],atol=1.e-13,rtol=0.)
    gap = abs(own.mean()-info['nominee'])
    for j,key in enumerate(keys):
        row = info['comparisons'][key]
        d,f = gain[:,j],table[:,j]
        err = [abs(d[0]-row['gain']),abs(f[0]-row['brier']),abs(by_name[row['winner']]-f[0]),
               abs(d[1:n+1].min()-row['omission'][0]),abs(d[1:n+1].max()-row['omission'][1])]
        if f[0]>0:
            err.append(abs(100*d[0]/f[0]-row['pct']))
        else:
            assert row['pct'] is None
        delta,rival = d[n+1:],f[n+1:]
        assert mass[rival<=0].sum()==row['undefined']
        for scale in ('absolute','relative'):
            if scale=='relative' and np.any(rival<=0):
                assert row[scale] is None
                continue
            q = quantiles(delta if scale=='absolute' else 100*delta/rival,mass)
            err.append(abs(np.array([row[scale][k] for k in ('95','975','99375')])-q).max())
        gap = max(gap,*err)
    assert gap<1.e-8
    return dict(records=record_gap,numeric=gap,contrasts=len(keys),rank=info['rank'])


def verify(pin):
    assert __debug__
    score = json.loads(check.pinned(scoring.OUT/'scores.json',pin).read_bytes())
    issued = json.loads(check.pinned(m.HOME/'issued.json',score['issued']).read_bytes())
    assert score['study']==issued['study']==1042 and issued['lock']==score['lock']
    assert issued['plan']==m.PLAN and issued['prior']==m.ISSUED
    m.freeze('frozen',score['lock'])
    m.freeze('assessment',score['assessment'])
    previous = json.loads(check.pinned(scoring.PREV/'assessment/scores.json',scoring.previous.SCORES).read_bytes())
    earlier = json.loads(check.pinned(scoring.previous.OUT/'scores.json',score['prior']).read_bytes())
    audit = json.loads(check.pinned(m.old.HOME/'verification.json',scoring.REVIEW).read_bytes())
    assert audit['scores']==score['prior']==scoring.SCORES and audit['decisions']
    reports,errors = replay(issued)
    for site,entry in issued['sites'].items():
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),entry['file']))
        sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
        file = '2026-12-14-division-live-history/'+site+'/later.npz'
        labels = b.load(check.pinned(b.BASE/file,sources[file]))
        for k in ('field','key'):
            np.testing.assert_equal(labels[k],packet[k])
        for tag in ('all','resolved'):
            r = review(site,tag,packet,labels['lag'],previous,earlier,score)
            reports[site][tag] = r
            print(site,tag,r,flush=True)
    primary = [score['panels'][s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(q['full']['absolute']['99375'][0]>0 and q['full']['omission'][0]>0 and
                 q['assignment']['absolute']['975'][0]>0 for q in primary)
    checks = {k:all(q[k]['absolute']['975'][0]>0 for q in primary)
              for k in ['refits','transition1040_full',*NAMES[:-1]]}
    assert score['passed']==passed and score['component_checks']==checks
    assert score['joint']==(passed and all(checks[k] for k in ['refits','transition1040_full',NAMES[7]]))
    result = dict(study=1042,scores=pin,records=reports,gradient_error=errors,decisions=True)
    print('Verified',m.old.save(m.HOME/'verification.json',result),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
