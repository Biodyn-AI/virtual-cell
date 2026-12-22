"""Study 1040. Independently reconstruct the posterior and every decision."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit, logsumexp
from scripts import division1040 as m
from scripts import division1040_score as scoring
from scripts import systems_division_renewal_verify as check
from scripts import systems_division_renewal as b

MODES = ('no_ramp','no_spike','white','shared','area','shape','joint')
NAMES = ['transition1040_'+k for k in (*MODES[:-1],'full','rotate')]+['transition1040']


def columns(x,p,index,mode):
    """Use marginal Gaussian covariances and conditional means directly."""
    s = np.eye(4)
    if mode!='white':
        s += np.diag([-.25]*3,-1)+np.diag([-.25]*3,1)
    profiles = [(np.zeros(4),.55,-1)]
    if mode!='no_ramp':
        for k in (2,3,4):
            profiles.append(((np.arange(4)<k)/np.sqrt(k),.20/3,0))
    if mode!='no_spike':
        for j in range(4):
            v = np.zeros(4)
            v[j] = 1
            if j:
                v[j-1] = -1
            profiles.append((v,.25/4,1))
    logs,terms = [],[]
    for v,mass,family in profiles:
        covariance = s+4*np.outer(v,v)
        logdet = np.log(np.linalg.det(covariance))
        amplitude = np.zeros((2,len(x)))
        density = np.full(len(x),np.log(mass))
        for k in {'area':[0],'shape':[1]}.get(mode,[0,1]):
            z = x[:,:,k]
            precision_z = np.linalg.solve(covariance,z.T)
            density -= .5*(logdet+(precision_z*z.T).sum(0))
            amplitude[k] = (2*v@precision_z).clip(-2,2)
        logs.append(density)
        a,c = amplitude
        terms.append((family,np.array([np.ones(len(x)),a,c,a*a,c*a,c*c])))
    logmass = np.stack(logs)
    prob = np.exp(logmass-logsumexp(logmass,axis=0))
    np.testing.assert_allclose(prob.sum(0),1.,rtol=0.,atol=2e-12)
    out = np.zeros((2,6,len(x)))
    for (family,entry),w in zip(terms[1:],prob[1:],strict=True):
        out[family] += entry*w
    raw = out.reshape(12,len(x)).T
    z = np.hstack([raw,(1.-.2/(p+.1))[:,None]*raw])
    if mode=='shared':
        return z
    return np.kron(np.r_[1.,np.eye(3)[index]/2],z)


def shift(delta,ids):
    groups = {}
    for j,key in enumerate(zip(ids['field'],ids['hour'],strict=True)):
        groups.setdefault(key,[]).append(j)
    indices = np.empty(len(delta),int)
    for ix in groups.values():
        indices[ix] = [ix[-1],*ix[:-1]]
    return delta[indices]


def replay(issued):
    fit = b.load(check.pinned(m.HOME/'model.npz',issued['model']))
    assert tuple(fit)==MODES and issued['names']==NAMES
    prior = json.loads(check.pinned(m.PILOT/'issued.json',m.PRIOR).read_bytes())
    anchor = json.loads(check.pinned(m.PATHS/'issued.json',m.ANCHOR).read_bytes())
    largest = max(r['pilot'] for r in prior['sites'].values())
    gradients = {k:32*v for k,v in fit.items()}
    report = {}
    for i,site in enumerate(('Clemson20','Granada','Clemson10')):
        ref = prior['sites'][site]
        saved = issued['sites'][site]
        source = b.load(check.pinned(m.PILOT/(site+'_measurements.npz'),ref['measurements']))
        start = b.load(check.pinned(m.PATHS/(site+'.npz'),anchor['sites'][site]['file']))
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),saved['file']))
        for key in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[key],start[key])
        np.testing.assert_equal(packet['names'],NAMES)
        p0 = start['pred'][:,3]
        assert start['names'][3]=='paths_anchor'
        n = len(source['target'])
        assert n==ref['pilot']==saved['pilot'] and len(p0)==ref['queries']==saved['queries']
        values = source['matrix'].astype(float)
        assert np.all(values[:,2:12:3]==1)
        x = np.stack([values[:,k:12:3] for k in (0,1)],axis=2)
        scales = np.quantile(abs(x[:n].reshape(-1,2)),.5,axis=0)/.67449
        x /= np.clip(scales,.125,1.5)
        np.testing.assert_equal(scales.clip(.125,1.5),saved['scale'])
        p = 1/(1+np.exp(-4*values[:,-1]))
        y = source['target'][:,0]==1
        odds = p0.clip(1.e-5,.99999)
        odds = np.log(odds/(1-odds))
        estimates = []
        for mode,coef in fit.items():
            for ix in np.array_split(np.arange(n),1+n//3072):
                z = columns(x[ix],p[ix],i,mode)
                residual = (p[ix]-y[ix])+p[ix]*(1-p[ix])*(z@coef)
                gradients[mode] += np.sqrt(largest/n)*(residual@z)
            updates = [columns(x[ix],p[ix],i,mode)@coef
                       for ix in np.array_split(np.arange(n,len(x)),1+len(p0)//3072)]
            dx = np.clip(np.concatenate(updates),-1.5,1.5)
            estimates.append(expit(odds+.35*dx))
        joint = estimates.pop()
        rotated = (p0+shift(joint-p0,packet)).clip(0,1)
        rebuilt = np.column_stack([*estimates,expit(odds+dx),rotated,joint])
        error = float(abs(rebuilt-packet['pred']).max())
        assert error<1.e-12
        report[site] = dict(forecast_error=error)
        print('Replayed',site,error,flush=True)
    gaps = {k:float(abs(v).max()) for k,v in gradients.items()}
    assert max(gaps.values())<1.e-8
    return report,gaps


def quantiles(x,mass):
    order = np.argsort(x)
    freq = mass[order].cumsum()
    # Interpolate among the implied ordered replicates without expanding them.
    q = np.array([[.025,.975],[.0125,.9875],[.003125,.996875]])*(freq[-1]-1)
    left = np.floor(q)
    def values(k):
        return x[order[np.searchsorted(freq,k,side='right')]]
    return values(left)+(q-left)*(values(np.ceil(q))-values(left))


def reduce(draws,old,added,chance):
    table = np.empty((len(draws),565))
    for k in range(0,len(draws),80):
        section = slice(k,k+80)
        w = draws[section].T
        a,c = old.T@w,added.T@w
        singles = np.vstack((a[:548],c[:9]))
        history = np.minimum(a.min(0),c[0])
        controls = c[1:].min(0)
        table[section] = np.vstack((singles,np.minimum(controls,history),history,singles.min(0),
                                    a[24:26].min(0),a[:26].min(0),controls,c[[1,2,9]].min(0),chance@w)).T
    return table


def review(site,tag,packet,lag,anchor,previous,score):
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
        added = np.column_stack((f['candidate'],loss))
        old = f['loss']
        labels = f['labels'].tolist()
    np.testing.assert_equal(saved['units'],units)
    controls = NAMES[:-1]
    extra_names = ['direction_joint',*controls]+[a+'+'+c for i,a in enumerate(controls) for c in controls[i+1:]]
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
    keys = labels[:548]+extra_names[:9]+['full','history1036','singles','public','original',
                                          'controls','refits','assignment']
    np.testing.assert_equal(saved['comparisons'],keys)
    assert len(point)==info['rivals']==150463 and list(info['comparisons'])==keys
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
    assert score['study']==issued['study']==1040 and issued['lock']==score['lock']
    assert issued['plan']==m.PLAN and issued['prior']==m.PRIOR and issued['anchor']==m.ANCHOR
    m.freeze('frozen',score['lock'])
    m.freeze('assessment',score['assessment'])
    previous = json.loads(check.pinned(scoring.PREV/'assessment/scores.json',score['prior']).read_bytes())
    audit = json.loads(check.pinned(scoring.PREV/'verification.json',scoring.REVIEW).read_bytes())
    assert audit['scores']==score['prior']==scoring.SCORES and audit['decisions']
    reports,errors = replay(issued)
    anchors = json.loads(check.pinned(m.PATHS/'issued.json',m.ANCHOR).read_bytes())
    for site,entry in issued['sites'].items():
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),entry['file']))
        start = b.load(check.pinned(m.PATHS/(site+'.npz'),anchors['sites'][site]['file']))
        sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
        file = '2026-12-14-division-live-history/'+site+'/later.npz'
        labels = b.load(check.pinned(b.BASE/file,sources[file]))
        for k in ('field','key'):
            np.testing.assert_equal(labels[k],packet[k])
        for tag in ('all','resolved'):
            r = review(site,tag,packet,labels['lag'],start['pred'][:,3],previous,score)
            reports[site][tag] = r
            print(site,tag,r,flush=True)
    primary = [score['panels'][s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(q['full']['absolute']['99375'][0]>0 and q['full']['omission'][0]>0 and
                 q['assignment']['absolute']['975'][0]>0 for q in primary)
    checks = {k:all(q[k]['absolute']['975'][0]>0 for q in primary)
              for k in ['refits','paths_anchor',*NAMES[:-1]]}
    assert score['passed']==passed and score['component_checks']==checks
    assert score['joint']==(passed and all(checks[k] for k in ['refits','paths_anchor',NAMES[2],NAMES[7]]))
    result = dict(study=1040,scores=pin,records=reports,gradient_error=errors,decisions=True)
    print('Verified',m.save(m.HOME/'verification.json',result),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
