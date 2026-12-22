"""1047. Replay hidden-state dynamics, filtered forecasts and paired comparisons."""
import json
import sys
import numpy as np
from scipy.special import expit,softmax
from scripts import division1047 as m
from scripts import division1047_score as scoring
from scripts import division1040_verify as old
from scripts.division1040_verify import quantiles
from scripts import systems_division_renewal_verify as check
from scripts import systems_division_renewal as b

MODES = ('memoryless','shuffled','fast','slow','additive','endpoint','joint')
NAMES = ['switch1047_'+k for k in ('memoryless','shuffled','fast','slow','additive',
                                   'endpoint','full','rotate')]+['switch1047']


def smooth(x,a,e):
    # Scaled forward filtering and backward smoothing using the posterior
    # at the next time divided by the corresponding one-step forecast.
    priors = [np.full((len(x),6),1/6)]
    posterior = []
    for symbol in x.T:
        weights = priors[-1]*e[:,symbol].T
        posterior.append(weights/weights.sum(1)[:,None])
        priors.append(posterior[-1]@a)
    state = posterior[-1]
    trans,emit = np.zeros_like(a),np.zeros_like(e)
    for t in range(x.shape[1]-1,-1,-1):
        emit += state.T@np.eye(9)[x[:,t]]
        if t:
            ratio = state/priors[t]
            trans += a*(posterior[t-1].T@ratio)
            state = posterior[t-1]*(ratio@a.T)
    return trans,emit


def rebuild(tokens,weights,stored):
    scores = []
    for i in range(-1,2):
        for j in range(-1,2):
            r = i*i+j*j
            scores.append([-1.5*r,.75*r,1.5*i,-1.5*i,1.5*j,-1.5*j])
    a = np.full((6,6),.06)
    np.fill_diagonal(a,.7)
    e = softmax(np.array(scores).T,1)
    baseline = np.c_[a,e]
    worst = abs(stored[0]-baseline).max()
    for step in range(1,7):
        counts = 128*baseline
        for seq,weight in zip(tokens,weights,strict=True):
            for j in range(8):
                select = (seq!=-1).sum(1)==8-j
                if np.any(select):
                    u,v = smooth(seq[select,j:],a,e)
                    counts += weight*np.c_[u,v]
        a,e = np.split(counts,[6],axis=1)
        a /= a.sum(1,keepdims=True)
        e /= e.sum(1,keepdims=True)
        worst = max(worst,abs(stored[step]-counts).max())
    assert worst<1.e-10
    return a,e,float(worst)


def features(levels,mode):
    blocks = []
    for q,r,e in levels:
        prior = r if mode=='shuffled' else (np.full_like(q,1/6) if mode=='memoryless' else q)
        f = softmax(np.log(prior)+np.log(e),axis=1)
        blocks.append(f if mode=='endpoint' else np.hstack((f,f-prior)))
    if mode=='fast':
        return blocks[0]
    if mode=='slow':
        return blocks[1]
    if mode!='additive':
        blocks.append(np.einsum('ni,nj->nij',blocks[0][:,:6],blocks[1][:,:6]).reshape(-1,36))
    return np.hstack(blocks)


def read(site,issued,priors,anchor,traces,coef,i):
    saved = issued['sites'][site]
    ref = priors['sites'][site]
    source = b.load(check.pinned(m.old.PILOT/(site+'_measurements.npz'),ref['measurements']))
    packet = b.load(check.pinned(m.HOME/(site+'.npz'),saved['file']))
    start = b.load(check.pinned(m.last.HOME/(site+'.npz'),anchor['sites'][site]['file']))
    for k in ('field','hour','birth','key'):
        np.testing.assert_equal(packet[k],start[k])
    np.testing.assert_equal(packet['names'],NAMES)
    assert start['names'][1]=='crossover1042_start'
    n = len(source['target'])
    assert n==ref['pilot']==saved['pilot'] and len(start['field'])==ref['queries']==saved['queries']
    path = m.TRACE/(site+'_measurements.npz')
    archive = b.load(check.pinned(path,traces['sites'][site]['measurements']))
    raw = archive['raw']
    codes = []
    for k,stride in enumerate((1,4)):
        index = np.arange(8,0,-1)*stride
        valid = archive['count'][:,None]>index
        delta = raw[:,index-stride]-raw[:,index]
        threshold = np.quantile(abs(delta[:n][valid[:n]]),.5,axis=0).clip(.02)
        np.testing.assert_equal(threshold,saved['thresholds'][k])
        channel = np.where(delta< -threshold,0,np.where(delta>threshold,2,1))
        codes.append(np.where(valid,channel@[3,1],-1))
    v = source['matrix'][:n].astype(float)
    steps = v[:,:12].reshape(-1,4,3)[:,:,:2]
    scales = np.median(abs(steps),axis=(0,1))/.67449
    x = steps/scales.clip(.125,1.5)
    p = expit(v[:,-1]*4)
    d = np.concatenate([old.columns(x[ix],p[ix],i,'joint')@coef
                        for ix in np.array_split(np.arange(n),n//3072+1)])
    offset = expit(4*v[:,-1]+.7*d.clip(-1.5,1.5))
    return (codes,offset,source['target'][:,0]==1,packet,start['pred'][:,1])


def replay(issued):
    fit = b.load(check.pinned(m.HOME/'model.npz',issued['model']))
    stored = fit.pop('dynamics')
    assert tuple(fit)==MODES and issued['names']==NAMES and stored.shape==(2,7,6,15)
    anchor = json.loads(check.pinned(m.last.HOME/'issued.json',m.ISSUED).read_bytes())
    earlier = json.loads(check.pinned(m.old.HOME/'issued.json',m.last.ISSUED).read_bytes())
    priors = json.loads(check.pinned(m.old.PILOT/'issued.json',m.old.PRIOR).read_bytes())
    traces = json.loads(check.pinned(m.TRACE/'issued.json',m.TRACES).read_bytes())
    beta = b.load(check.pinned(m.old.HOME/'model.npz',earlier['model']))['joint']
    samples = {s:read(s,issued,priors,anchor,traces,beta,i)
               for i,s in enumerate(('Clemson20','Granada','Clemson10'))}
    sizes = np.array([len(row[1]) for row in samples.values()])
    weights = np.sqrt(sizes.max()/sizes)
    models = [rebuild([z[k][:len(p)] for z,p,*_ in samples.values()],weights,stored[k])
              for k in (0,1)]
    gradients = {k:16*v[0] for k,v in fit.items()}
    report = {}
    for i,(site,(tokens,p,y,packet,start)) in enumerate(samples.items()):
        n = len(y)
        states = []
        for seq,(a,e,_) in zip(tokens,models,strict=True):
            prior = np.full((len(seq),6),1/6)
            for s in seq[:,:-1].T:
                posterior = softmax(np.log(prior)+np.log(e[:,s].T),1)
                prior = np.where((s<0)[:,None],prior,posterior@a)
            rotated = np.r_[n-1,np.arange(n-1),old.shift(np.arange(n,len(seq)),packet)]
            states.append((prior,prior[rotated],e[:,seq[:,-1]].T))
        probabilities = []
        base = np.log(start/(1-start))
        for mode,coef in fit.items():
            z = features(states,mode)
            center = np.average(z[:n],axis=0,weights=p*(1-p))
            np.testing.assert_allclose(center,coef[i+1],rtol=0.,atol=1.e-11)
            z -= center
            d = z@coef[0]
            residual = p-y+p*(1-p)*d[:n]
            gradients[mode] += weights[i]*(residual@z[:n])
            dx = d[n:].clip(-1.5,1.5)
            probabilities.append(expit(base+.6*dx))
            del z
        joint = probabilities.pop()
        rotated = (start+old.shift(joint-start,packet)).clip(0,1)
        rebuilt = np.column_stack([*probabilities,expit(base+dx),rotated,joint])
        error = float(abs(rebuilt-packet['pred']).max())
        assert error<1.e-11
        report[site] = dict(forecast_error=error)
        print('Replayed',site,error,flush=True)
    gaps = {k:float(abs(v).max()) for k,v in gradients.items()}
    assert max(gaps.values())<1.e-8
    return report,gaps,[s[-1] for s in models]


def reduce(draws,old,added,chance):
    table = np.empty((len(draws),583))
    for k in range(0,len(draws),80):
        section = slice(k,k+80)
        w = draws[section].T
        a,c = old.T@w,added.T@w
        singles = np.vstack((a[:548],c[:9],c[37:46],c[74:83]))
        history = np.minimum(a.min(0),c[:75].min(0))
        controls = c[75:].min(0)
        table[section] = np.vstack((singles,np.minimum(controls,history),history,singles.min(0),
                                    a[24:26].min(0),a[:26].min(0),controls,c[[75,76,83]].min(0),chance@w)).T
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
    extra_names = past+['crossover1042',*controls]+[a+'+'+c for i,a in enumerate(controls) for c in controls[i+1:]]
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
    keys = labels[:548]+extra_names[:9]+extra_names[37:46]+extra_names[74:83]+['full','history1042','singles','public','original',
                                          'controls','refits','assignment']
    np.testing.assert_equal(saved['comparisons'],keys)
    assert len(point)==info['rivals']==150537 and list(info['comparisons'])==keys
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
    assert score['study']==issued['study']==1047 and issued['lock']==score['lock']
    assert issued['plan']==m.PLAN and issued['prior']==m.ISSUED and issued['traces']==m.TRACES
    m.freeze('frozen',score['lock'])
    m.freeze('assessment',score['assessment'])
    previous = json.loads(check.pinned(scoring.PREV/'assessment/scores.json',scoring.previous.previous.SCORES).read_bytes())
    earlier = json.loads(check.pinned(scoring.previous.OUT/'scores.json',score['prior']).read_bytes())
    audit = json.loads(check.pinned(m.last.HOME/'verification.json',scoring.REVIEW).read_bytes())
    assert audit['scores']==score['prior']==scoring.SCORES and audit['decisions']
    reports,errors,model_gap = replay(issued)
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
    result = dict(study=1047,scores=pin,records=reports,gradient_error=errors,dynamics=model_gap,decisions=True)
    print('Verified',m.old.save(m.HOME/'verification.json',result),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
