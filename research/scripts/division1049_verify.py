"""1049. Verify true-step posteriors, covariance regressions and all paired contrasts."""
import json
import sys
import numpy as np
from scipy.special import expit,logsumexp
from scripts import division1049 as m
from scripts import division1049_score as scoring
from scripts import division1040_verify as old
from scripts.division1040_verify import quantiles
from scripts import systems_division_renewal_verify as check
from scripts import systems_division_renewal as b

MODES = ('exact','constant','raw','independent','regimes','additive','joint')
NAMES = ['motion1049_'+k for k in ('exact','constant','raw','independent','regimes',
                                   'additive','full','rotate')]+['motion1049']


def observed(seq,field,hour):
    displacement = seq[:,1:,2:]-seq[:,:-1,2:]
    shape = seq[:,1:,:2]-seq[:,:-1,:2]
    shift = np.minimum(3,np.hypot(shape[:,:,0],shape[:,:,1])/.15)
    noise = np.column_stack([shift[:,-1],(shift[:,1:]+shift[:,:-1])[:,::-1]/2,shift[:,0]])
    v = displacement[:,::-1]
    _,groups,count = np.unique(np.column_stack((field,hour)),axis=0,
                               return_inverse=True,return_counts=True)
    total = np.column_stack([np.bincount(groups,weights=q) for q in v.reshape(-1,8).T])
    local = v-(total[groups].reshape(-1,4,2)-v)/(3+count[groups])[:,None,None]
    return v,local,.1+.3*noise


def features(v,sd,mode):
    variance = sd**2
    if mode=='exact':
        variance.fill(0.)
    if mode=='constant':
        variance.fill(.16)
    noise = np.zeros((len(v),4,4))
    for j in range(4):
        noise[:,j,j] = variance[:,j]+variance[:,j+1]
        if j:
            noise[:,j-1,j] = noise[:,j,j-1] = -variance[:,j]
    modes = [([.35]*4,0.),([1.5]*4,0.),([1.]*4,.75),
             ([1.25,1.25,.625,.375],.65),([.375,.625,1.25,1.25],.65)]
    logprobs,columns = [],[]
    for speeds,rho in modes:
        if mode=='independent':
            rho = 0.
        c = noise.copy()
        for i,u in enumerate(speeds):
            for j,w in enumerate(speeds):
                c[:,i,j] += u*w*rho**abs(i-j)
        precision = np.linalg.inv(c)
        mahal = np.einsum('nit,nij,njt->n',v,precision,v)
        logprobs.append(-np.log(np.linalg.det(c))-.5*mahal)
        # Recover the true step by subtracting conditional observation error.
        residual = noise@precision@v
        mean = v-residual
        norm = np.linalg.norm(mean,axis=2)**2
        scaled = mean/(1+norm[:,:,None])**.5
        columns.append(np.c_[np.ones(len(v)),np.log(1+norm[:,-1]),np.log(1+norm.mean(1)),
                             np.log(1+(residual[:,-1]**2).sum(1)),
                             (scaled[:,-1]*scaled[:,-2]).sum(1)])
    weights = np.exp(logprobs-logsumexp(logprobs,axis=0))
    return np.hstack([z*w[:,None] for z,w in zip(columns,weights,strict=True)])


def read(site,packet,saved,y):
    files = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    path = '2026-12-14-division-live-history/'+site+'/pilot.npz'
    with np.load(check.pinned(b.BASE/path,files[path])) as f:
        h = f['x'][:,0]
        rows = np.flatnonzero(np.isin(h,np.arange(24,48,2)))
        assert len(y)==len(rows)
        np.testing.assert_equal(y,f['lag'][rows]>0)
        keys = np.r_[f['key'][rows],packet['key']]
        field = np.r_[f['field'][rows],packet['field']]
        hour = np.r_[h[rows],packet['hour']]
    item = 'history_'+site+'.npz'
    assert saved['source']==b.manifest(m.HISTORY/'SHA256SUMS',m.SEQUENCE)[item]
    ix = np.r_[rows,np.arange(len(h),len(h)+len(packet['key']))]
    with np.load(check.pinned(m.HISTORY/item,saved['source'])) as f:
        assert int(f['train_n'])==len(h) and f['mask'][ix,:5].all()
        for k,r in [('hour',hour),('field',field),('key',keys)]:
            np.testing.assert_equal(f[k][ix],r)
        seq = f['seq'][ix,:5].astype(float)
    raw,v,error = observed(seq,field,hour)
    scale = np.quantile(np.hypot(v[:len(y),:,0],v[:len(y),:,1]),.5)/np.sqrt(np.log(4))
    scale = max(scale,.01)
    assert abs(scale-saved['scale'])<1.e-12
    def cap(x):
        z = x/scale
        return z/np.maximum(np.linalg.norm(z,axis=2,keepdims=True)/6,1.)
    return cap(raw),cap(v),error


def replay(issued):
    fit = b.load(check.pinned(m.HOME/'model.npz',issued['model']))
    assert tuple(fit)==MODES and issued['names']==NAMES
    earlier = json.loads(check.pinned(m.old.HOME/'issued.json',m.last.ISSUED).read_bytes())
    prior = json.loads(check.pinned(m.old.PILOT/'issued.json',m.old.PRIOR).read_bytes())
    anchor = json.loads(check.pinned(m.last.HOME/'issued.json',m.ISSUED).read_bytes())
    beta = b.load(check.pinned(m.old.HOME/'model.npz',earlier['model']))['joint']
    largest = max(r['pilot'] for r in prior['sites'].values())
    gradients = {k:16*v[0] for k,v in fit.items()}
    report = {}
    for i,site in enumerate(('Clemson20','Granada','Clemson10')):
        ref = prior['sites'][site]
        saved = issued['sites'][site]
        source = b.load(check.pinned(m.old.PILOT/(site+'_measurements.npz'),ref['measurements']))
        start = b.load(check.pinned(m.last.HOME/(site+'.npz'),anchor['sites'][site]['file']))
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),saved['file']))
        for key in ('field','hour','birth','key'):
            np.testing.assert_equal(packet[key],start[key])
        np.testing.assert_equal(packet['names'],NAMES)
        p0 = start['pred'][:,1]
        assert start['names'][1]=='crossover1042_start'
        n = len(source['target'])
        assert n==ref['pilot']==saved['pilot'] and len(p0)==ref['queries']==saved['queries']
        values = source['matrix'].astype(float)
        x = np.stack([values[:n,k:12:3] for k in (0,1)],axis=2)
        scales = np.quantile(abs(x.reshape(-1,2)),.5,axis=0)/.67449
        x /= np.clip(scales,.125,1.5)
        p = expit(4*values[:,-1])
        prior_change = np.concatenate([old.columns(x[ix],p[ix],i,'joint')@beta
                                       for ix in np.array_split(np.arange(n),n//3072+1)])
        r = expit(4*values[:n,-1]+.7*prior_change.clip(-1.5,1.5))
        y = source['target'][:,0]==1
        del values,x,source
        raw,v,sd = read(site,packet,saved,y)
        probabilities = []
        base = np.log(p0/(1-p0))
        for mode,coef in fit.items():
            step = raw if mode=='raw' else v
            if mode not in ('additive','joint'):
                moments = np.vstack([features(step[ix],sd[ix],mode)
                                     for ix in np.array_split(np.arange(len(v)),len(v)//8192+1)])
            z = moments[:,::5] if mode=='regimes' else moments
            if mode!='additive':
                z = np.hstack([z,z*(1.-.2/(p+.1))[:,None]])
            center = np.average(z[:n],axis=0,weights=r*(1-r))
            np.testing.assert_allclose(center,coef[i+1],rtol=0.,atol=1.e-11)
            d = z@coef[0]-center@coef[0]
            residual = r-y+r*(1-r)*d[:n]
            gradients[mode] += np.sqrt(largest/n)*(residual@z[:n]-residual.sum()*center)
            dx = d[n:].clip(-1.5,1.5)
            probabilities.append(expit(base+.35*dx))
            del z
        joint = probabilities.pop()
        rotated = (p0+old.shift(joint-p0,packet)).clip(0,1)
        rebuilt = np.column_stack([*probabilities,expit(base+dx),rotated,joint])
        error = float(abs(rebuilt-packet['pred']).max())
        assert error<1.e-11
        report[site] = dict(forecast_error=error)
        print('Replayed',site,error,flush=True)
        del moments,v,raw,sd
    gaps = {k:float(abs(v).max()) for k,v in gradients.items()}
    assert max(gaps.values())<1.e-8
    return report,gaps


def reduce(draws,old,added,chance):
    table = np.empty((len(draws),592))
    for k in range(0,len(draws),80):
        section = slice(k,k+80)
        w = draws[section].T
        a,c = old.T@w,added.T@w
        singles = np.vstack((a[:548],c[:9],c[37:46],c[74:83],c[111:120]))
        history = np.minimum(a.min(0),c[:112].min(0))
        controls = c[112:].min(0)
        table[section] = np.vstack((singles,np.minimum(controls,history),history,singles.min(0),
                                    a[24:26].min(0),a[:26].min(0),controls,c[[112,113,120]].min(0),chance@w)).T
    return table


def review(site,tag,packet,lag,previous,earlier,score,anchor):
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
    np.testing.assert_equal(saved['units'],units)
    controls = NAMES[:-1]
    extra_names = past+['switch1047',*controls]+[a+'+'+c for i,a in enumerate(controls) for c in controls[i+1:]]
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
    keys = labels[:548]+extra_names[:9]+extra_names[37:46]+extra_names[74:83]+extra_names[111:120]+['full','history1047','singles','public','original',
                                          'controls','refits','assignment']
    np.testing.assert_equal(saved['comparisons'],keys)
    assert len(point)==info['rivals']==150574 and list(info['comparisons'])==keys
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
    assert score['study']==issued['study']==1049 and issued['lock']==score['lock']
    assert issued['plan']==m.PLAN and issued['prior']==m.ISSUED and issued['history']==m.SEQUENCE
    m.freeze('frozen',score['lock'])
    m.freeze('assessment',score['assessment'])
    previous = json.loads(check.pinned(scoring.PREV/'assessment/scores.json',scoring.previous.previous.previous.SCORES).read_bytes())
    earlier = json.loads(check.pinned(scoring.previous.OUT/'scores.json',score['prior']).read_bytes())
    audit = json.loads(check.pinned(scoring.previous.m.HOME/'verification.json',scoring.REVIEW).read_bytes())
    assert audit['scores']==score['prior']==scoring.SCORES and audit['decisions']
    reports,errors = replay(issued)
    anchor = json.loads(check.pinned(m.last.HOME/'issued.json',m.ISSUED).read_bytes())
    for site,entry in issued['sites'].items():
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),entry['file']))
        start = b.load(check.pinned(m.last.HOME/(site+'.npz'),anchor['sites'][site]['file']))
        assert start['names'][1]=='crossover1042_start'
        sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
        file = '2026-12-14-division-live-history/'+site+'/later.npz'
        labels = b.load(check.pinned(b.BASE/file,sources[file]))
        for k in ('field','key'):
            np.testing.assert_equal(labels[k],packet[k])
        for tag in ('all','resolved'):
            r = review(site,tag,packet,labels['lag'],previous,earlier,score,start['pred'][:,1])
            reports[site][tag] = r
            print(site,tag,r,flush=True)
    primary = [score['panels'][s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(q['full']['absolute']['99375'][0]>0 and q['full']['omission'][0]>0 and
                 q['assignment']['absolute']['975'][0]>0 for q in primary)
    checks = {k:all(q[k]['absolute']['975'][0]>0 for q in primary)
              for k in ['refits','crossover1042_start',*NAMES[:-1]]}
    assert score['passed']==passed and score['component_checks']==checks
    assert score['joint']==(passed and all(checks[k] for k in ['refits','crossover1042_start',NAMES[2],NAMES[3],NAMES[7]]))
    result = dict(study=1049,scores=pin,records=reports,gradient_error=errors,decisions=True)
    print('Verified',m.old.save(m.HOME/'verification.json',result),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
