"""Study 1062. Rebuild native trajectories, fitted solutions and all paired contrasts."""
import json
import sys
import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import division1062 as m
from scripts import division1062_score as scoring
from scripts import division1040_verify as old
from scripts.division1040_verify import quantiles
from scripts import systems_division_renewal_verify as check
from scripts import systems_division_renewal as b

MODES = ('coarse','pooled','gaussian','shape','motion','tree','joint')
NAMES = ['cadence1062_'+k for k in ('coarse','pooled','gaussian','shape','motion',
                                    'tree','full','rotate')]+['cadence1062']


def changes(path,scale):
    delta = path[:,:-1,:2]-path[:,1:,:2]
    norm = np.hypot(*delta.transpose(2,0,1))
    unit = delta/np.where(norm==0,1,norm)[:,:,None]
    length = np.arcsinh(5*norm/scale[:,None])
    ratio = path[:,:-1,2:]/path[:,1:,2:]
    return np.dstack([np.arcsinh(10*np.log(ratio)),unit*length[:,:,None]])


def summarize(steps,classes):
    d = steps.shape[1]*2
    table = []
    for label in range(5):
        a = steps[classes==label]
        geometry = a[:,:,:2].reshape(len(a),d)
        second = np.einsum('ni,nj->ij',geometry,geometry)
        radial = np.einsum('nid,njd->ij',a[:,:,2:],a[:,:,2:])/2
        table.append(np.r_[len(a),geometry.sum(0),second.ravel(),radial.ravel()])
    return np.stack(table)


def profiles(steps,stats,mode):
    size = 2*steps.shape[1]
    n = len(steps)
    def score(x,c):
        lower = np.linalg.cholesky(c+np.eye(size)*.05)
        distance = (np.linalg.solve(lower,x.T)**2).sum(0)
        if mode!='gaussian':
            distance = (size+8)*np.log(1+distance/8)
        return -np.log(np.diag(lower)).sum()-.5*distance
    def likelihood(moments):
        mean = moments[1:size+1]
        cov = moments[1+size:size*size+size+1].reshape(size,size)-mean[:,None]*mean
        movement = moments[size*size+size+1:].reshape(size//2,size//2)
        geom = score(steps[:,:,:2].reshape(n,size)-mean,cov)
        mov = score(np.hstack((steps[:,:,2],steps[:,:,3])),np.kron(np.eye(2),movement))
        return np.stack((geom*(mode!='motion'),mov*(mode!='shape')))
    base = stats[0]/stats[0,0]
    reference = likelihood(base)
    conditional = []
    for row in stats[1:]:
        block = stats[1:].sum(0) if mode=='pooled' else row
        conditional.append(likelihood((block+base*48)/(block[0]+48))-reference)
    g,v = np.stack(conditional,axis=1)
    weights = stats[1:,0]+1
    def marginal(z):
        return np.log(np.average(np.exp(z),axis=0,weights=weights))
    return np.c_[(g+v).T,marginal(g),marginal(v),marginal(g+v)].clip(-8,8)/4


def forest(values,params):
    forecast = np.full(len(values),params['root'].item())
    start = 0
    for length in params['lengths']:
        nodes = params['splits'][start:start+length]
        start += length
        queue = [(0,np.arange(len(values)))]
        while queue:
            node,indices = queue.pop()
            feature,threshold,left,right,leaf,delta = nodes[node]
            if leaf:
                forecast[indices] += delta
            else:
                low = values[indices,int(feature)]<=threshold
                queue.extend([(int(left),indices[low]),(int(right),indices[~low])])
    assert start==len(params['splits'])
    return forecast


def read(site,packet,saved,y,projected):
    files = json.loads(b.previous('inputs.json').read_text())['panels']['history_'+site]['inputs']
    def fetch(k):
        file = '2026-12-14-division-live-history/'+site+'/'+k+'.npz'
        return b.load(check.pinned(b.BASE/file,files[file]))
    pilot,query = fetch('pilot'),fetch('query')
    h = pilot['x'][:,0]
    assert set(h)==set(np.arange(2,46.1,.5))
    rows = np.flatnonzero(np.isin(h,np.arange(24,48,2)))
    np.testing.assert_equal(y,pilot['lag'][rows]>0)
    for k in ['key','field']:
        np.testing.assert_equal(packet[k],query[k])
    np.testing.assert_equal(packet['hour'],query['x'][:,0])
    x,field,keys = (np.concatenate([pilot[k],query[k]]) for k in ('x','field','key'))
    rate = 2 if site=='Granada' else 4
    labels = np.ceil(pilot['lag']*(2./rate)).clip(0,4).astype(int)
    trajectory = saved['trajectory']
    assert np.bincount(labels).tolist()==trajectory['delays'] and trajectory['steps']==rate*2
    factors = b.load(check.pinned(m.HOME/(site+'_moments.npz'),trajectory['moments']))
    parts = {k:np.zeros_like(block) for k,block in factors.items()}
    select = np.r_[rows,np.arange(len(h),len(x))]
    position = np.full(len(x),-1)
    position[select] = np.arange(len(select))
    fold = np.full(len(select),6,dtype=int)
    raw = {'joint':np.full((len(select),rate*2,4),np.nan),'coarse':np.full((len(select),4,4),np.nan)}
    geometry = m.last.HOME/'geometry'/(site+'_geometry.npz')
    with np.load(check.pinned(geometry,projected['file'])) as archive:
        for index,v in enumerate(np.unique(field)):
            ids = np.flatnonzero(field==v)
            obs = archive['obs'+str(v)]
            arcs = archive['arcs'+str(v)]
            count = np.bincount(arcs[:,0])
            entries = np.bincount(arcs[:,1])
            pred = {j:i for i,j in arcs if count[i]==entries[j]==1}
            lookup = dict(zip(obs[:,1],range(len(obs)),strict=True))
            cur = np.array([lookup[k] for k in keys[ids]])
            chain = [cur]
            for _ in range(2*rate):
                chain.append(np.array([pred[k] for k in chain[-1]]))
            path = obs[np.column_stack(chain)]
            np.testing.assert_equal(path[:,:,0],x[ids,:1]*rate-np.arange(2*rate+1))
            scale = np.exp(.5*(x[ids,15].astype(float)-x[ids,13]))
            keep = position[ids]>=0
            train = ids<len(h)
            fold[position[ids[keep&train]]] = index%6
            for key,step in [('joint',1),('coarse',rate//2)]:
                series = changes(path[:,::step,2:],scale)
                raw[key][position[ids[keep]]] = series[keep]
                # Add one recording only to folds allowed to use it.
                summary = summarize(series[train],labels[ids[train]])
                parts[key][np.arange(7)!=index%6] += summary
    assert np.all(fold[:len(y)]<6) and np.all(fold[len(y):]==6)
    for key in parts:
        np.testing.assert_allclose(parts[key],factors[key],atol=2.e-8,rtol=1.e-11)
    native = raw['joint'] if rate==4 else raw['joint'][:,:,None,:].repeat(2,axis=2)
    result = {'steps':native.reshape(len(select),32)}
    for mode in MODES:
        if mode=='tree':
            continue
        key = 'coarse' if mode=='coarse' else 'joint'
        z = np.full((len(select),7),np.nan)
        for k,block in enumerate(parts[key]):
            ix = np.flatnonzero(fold==k)
            for batch in np.array_split(ix,len(ix)//8192+1):
                if len(batch):
                    z[batch] = profiles(raw[key][batch],block,mode)
        assert np.isfinite(z).all()
        result[mode] = z
    return result


def replay(issued):
    fit = b.load(check.pinned(m.HOME/'model.npz',issued['model']))
    assert set(fit)==set(MODES)|{'root','splits','lengths'} and issued['names']==NAMES
    projected = json.loads(check.pinned(m.last.HOME/'projected.json',m.PROJECTED).read_bytes())
    m.last.freeze('projection2',projected['lock'])
    assert projected['plan']==m.last.PLAN
    earlier = json.loads(check.pinned(m.old.HOME/'issued.json',m.seed.ISSUED).read_bytes())
    prior = json.loads(check.pinned(m.old.PILOT/'issued.json',m.old.PRIOR).read_bytes())
    anchor = json.loads(check.pinned(m.last.HOME/'issued.json',m.ISSUED).read_bytes())
    beta = b.load(check.pinned(m.old.HOME/'model.npz',earlier['model']))['joint']
    largest = max(r['pilot'] for r in prior['sites'].values())
    gradients = {k:16*fit[k][0] for k in MODES if k!='tree'}
    training,targets,weights = [],[],[]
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
        p0 = start['pred'][:,2]
        assert start['names'][2]=='link1058_position'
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
        profiles = read(site,packet,saved,y,projected['sites'][site])
        probabilities = []
        base = np.log(p0/(1-p0))
        for mode in MODES:
            z = profiles.get(mode,profiles['joint'])
            z = np.hstack([z,z*(1.-.2/(p+.1))[:,None]])
            if mode=='tree':
                z = np.hstack([z,profiles['steps']])
            center = np.average(z[:n],axis=0,weights=r*(1-r))
            coef = fit[mode]
            np.testing.assert_allclose(center,coef[i+(mode!='tree')],rtol=0.,atol=1.e-11)
            if mode=='tree':
                values = np.round(z-center,6)
                training.append(values[:n].copy())
                weight = r*(1-r)
                targets.append((y-r)/np.maximum(weight,.001))
                weights.append(np.sqrt(largest/n)*weight)
                dx = forest(values[n:],fit).clip(-1.5,1.5)
                del values
            else:
                d = z@coef[0]-center@coef[0]
                residual = r-y+r*(1-r)*d[:n]
                gradients[mode] += np.sqrt(largest/n)*(residual@z[:n]-residual.sum()*center)
                dx = d[n:].clip(-1.5,1.5)
            probabilities.append(expit(base+.5*dx))
            del z
        joint = probabilities.pop()
        rotated = (p0+old.shift(joint-p0,packet)).clip(0,1)
        rebuilt = np.column_stack([*probabilities,expit(base+dx),rotated,joint])
        error = float(abs(rebuilt-packet['pred']).max())
        assert error<1.e-11
        report[site] = dict(forecast_error=error)
        print('Replayed',site,error,flush=True)
        del profiles
    forest_fit = HistGradientBoostingRegressor(max_iter=50,max_bins=63,min_samples_leaf=100,
        random_state=1062,l2_regularization=16,max_leaf_nodes=15,learning_rate=.08,early_stopping=False)
    x = np.concatenate(training)
    forest_fit.fit(x,np.concatenate(targets),sample_weight=np.hstack(weights))
    gaps = {k:float(abs(v).max()) for k,v in gradients.items()}
    gaps['tree_refit'] = float(abs(forest(x,fit)-forest_fit.predict(x)).max())
    assert max(gaps.values())<1.e-8,gaps
    return report,gaps


def reduce(draws,old,added,chance):
    table = np.empty((len(draws),611))
    for k in range(0,len(draws),80):
        section = slice(k,k+80)
        w = draws[section].T
        a,c = old.T@w,added.T@w
        singles = np.vstack((a[:548],c[:9],c[37:46],c[74:83],c[111:120],c[148:157],c[185:194]))
        history = np.minimum(a.min(0),c[:186].min(0))
        controls = c[186:].min(0)
        table[section] = np.vstack((singles,np.minimum(controls,history),history,singles.min(0),
                                    a[24:26].min(0),a[:26].min(0),controls,c[[186,187,194]].min(0),chance@w,a.min(0))).T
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
    extra_names = past+['link1058',*controls]+[a+'+'+c for i,a in enumerate(controls) for c in controls[i+1:]]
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
    np.testing.assert_allclose(saved['base_minima'],table[:,-1],atol=1.e-13,rtol=0.)
    np.testing.assert_equal(saved['base_singles'],old[:,:548])
    np.testing.assert_equal(saved['base_points'],old.mean(0))
    table = table[:,:-1]
    point = np.r_[old.mean(0),added.mean(0)]
    keys = labels[:548]+extra_names[:9]+extra_names[37:46]+extra_names[74:83]+extra_names[111:120]+extra_names[148:157]+extra_names[185:194]+['full','history1058','singles','public','original',
                                          'controls','refits','assignment']
    np.testing.assert_equal(saved['comparisons'],keys)
    assert len(point)==info['rivals']==150648 and list(info['comparisons'])==keys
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
    assert score['study']==issued['study']==1062 and issued['lock']==score['lock']
    assert issued['plan']==m.PLAN and issued['prior']==m.ISSUED and issued['projection']==m.PROJECTED
    m.freeze('frozen',score['lock'])
    m.freeze('assessment',score['assessment'])
    previous = json.loads(check.pinned(scoring.PREV/'assessment/scores.json',scoring.previous.previous.previous.previous.previous.SCORES).read_bytes())
    earlier = json.loads(check.pinned(scoring.previous.OUT/'scores.json',score['prior']).read_bytes())
    audit = json.loads(check.pinned(scoring.previous.m.HOME/'verification.json',scoring.REVIEW).read_bytes())
    assert audit['scores']==score['prior']==scoring.SCORES and audit['decisions']
    reports,errors = replay(issued)
    anchor = json.loads(check.pinned(m.last.HOME/'issued.json',m.ISSUED).read_bytes())
    for site,entry in issued['sites'].items():
        packet = b.load(check.pinned(m.HOME/(site+'.npz'),entry['file']))
        start = b.load(check.pinned(m.last.HOME/(site+'.npz'),anchor['sites'][site]['file']))
        assert start['names'][2]=='link1058_position'
        sources = json.loads(b.previous('scored.json').read_text())['checks']['history_'+site]['sources']
        file = '2026-12-14-division-live-history/'+site+'/later.npz'
        labels = b.load(check.pinned(b.BASE/file,sources[file]))
        for k in ('field','key'):
            np.testing.assert_equal(labels[k],packet[k])
        for tag in ('all','resolved'):
            r = review(site,tag,packet,labels['lag'],previous,earlier,score,start['pred'][:,2])
            reports[site][tag] = r
            print(site,tag,r,flush=True)
    primary = [score['panels'][s]['all']['comparisons'] for s in ('Clemson20','Granada')]
    passed = all(q['full']['absolute']['99375'][0]>0 and q['full']['omission'][0]>0 and
                 q['assignment']['absolute']['975'][0]>0 for q in primary)
    checks = {k:all(q[k]['absolute']['975'][0]>0 for q in primary)
              for k in ['refits','link1058_position',*NAMES[:-1]]}
    assert score['passed']==passed and score['component_checks']==checks
    assert score['joint']==(passed and all(checks[k] for k in ['refits','link1058_position',NAMES[0],NAMES[1],NAMES[5],NAMES[7]]))
    result = dict(study=1062,scores=pin,records=reports,gradient_error=errors,decisions=True)
    print('Verified',m.old.save(m.HOME/'verification.json',result),flush=True)


if __name__=='__main__':
    verify(sys.argv[1])
