"""Study 1062. Trajectory evidence at native cadence under uncertain split timing."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit,logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import division1040 as old
from scripts import division1042 as seed
from scripts import division1058 as last
from scripts.systems_division_renewal import checked,digest,manifest

HOME = old.b.BASE/'2026-12-21-division-1062'
PLAN = '73c26af1b5fd657a6f6b995be776d0c6bea2f6cd69082e1aa62f14806f1c72df'
ISSUED = 'b53a535fd11b5a43c204365e65df6448ff802ddcde4a92ef11f0f99dc8a9f177'
PROJECTED = last.PROJECTED
FITS = ('coarse','pooled','gaussian','shape','motion','tree','joint')
NAMES = ['cadence1062_'+k for k in (*FITS[:-1],'full','rotate')]+['cadence1062']


def freeze(key,pin):
    assert __debug__
    for rel,value in manifest(HOME/(key+'.sha256'),pin).items():
        checked(HOME/rel,value)
        checked(Path(rel).relative_to('repo'),value)
    checked(Path('docs/division1062_plan.md'),PLAN)


def increments(path,scale):
    shape = np.arcsinh(-np.diff(np.log(path[:,:,2:]),axis=1)/.1)
    velocity = -np.diff(path[:,:,:2],axis=1)/scale[:,None,None]
    d = np.linalg.norm(velocity,axis=2,keepdims=True)
    velocity *= np.arcsinh(d/.2)/np.maximum(d,1.e-100)
    return np.concatenate([shape,velocity],axis=2)


def moments(x,labels):
    # Store counts, geometry sums, geometry products and isotropic position products.
    steps = x.shape[1]
    out = np.zeros((5,1+2*steps+5*steps**2))
    for k in range(5):
        sample = x[labels==k]
        geom = sample[:,:,:2].reshape(len(sample),2*steps)
        dx,dy = sample[:,:,2],sample[:,:,3]
        out[k] = np.r_[len(sample),geom.sum(0),(geom.T@geom).ravel(),
                       ((dx.T@dx+dy.T@dy)/2).ravel()]
    return out


def fold_stats(x,y,fold):
    blocks = []
    for k in range(6):
        rows = np.flatnonzero(fold==k)
        blocks.append(sum(moments(x[rows[ix]],y[rows[ix]]) for ix in old.batches(len(rows))))
    return np.stack([sum(block for j,block in enumerate(blocks) if j!=i) for i in range(7)])


def log_density(residual,covariance,gaussian):
    # The last axis indexes independent spatial coordinates sharing a time covariance.
    n,d,count = residual.shape
    scale = covariance+.05*np.eye(d)
    precision = np.linalg.inv(scale)
    energy = np.einsum('nik,ij,njk->n',residual,precision,residual,optimize=True)
    penalty = energy if gaussian else (8+d*count)*np.log1p(energy/8)
    return -.5*(count*np.linalg.slogdet(scale)[1]+penalty)


def evidence(x,stats,mode):
    n,steps,_ = x.shape
    d = steps*2
    probs = (stats[1:,0]+1)/(stats[1:,0].sum()+4)
    if mode=='pooled':
        stats = np.vstack([stats[0],np.tile(stats[1:].sum(0),(4,1))])
    background = stats[0]/stats[0,0]
    means = (stats[1:]+48*background)/(stats[1:,:1]+48)
    shape,motion = [],[]
    for state in np.vstack((background,means)):
        mean = state[1:1+d]
        covariance = state[1+d:1+d+d*d].reshape(d,d)-np.outer(mean,mean)
        delta = x[:,:,:2].reshape(n,d)-mean
        shape.append(log_density(delta[:,:,None],covariance,mode=='gaussian'))
        motion.append(log_density(x[:,:,2:],state[-steps**2:].reshape(steps,steps),mode=='gaussian'))
    g = np.array(shape[1:])-shape[0]
    v = np.array(motion[1:])-motion[0]
    if mode=='shape':
        v.fill(0.)
    if mode=='motion':
        g.fill(0.)
    joint = g+v
    integrated = [logsumexp(z+np.log(probs[:,None]),axis=0) for z in (g,v,joint)]
    return np.column_stack((joint.T,*integrated)).clip(-8,8)/4


def extract(site,projection,ids,y):
    files = last.source(site)
    def fetch(k):
        file = '2026-12-14-division-live-history/'+site+'/'+k+'.npz'
        return old.b.load(checked(old.b.BASE/file,files[file]))
    pilot,query = fetch('pilot'),fetch('query')
    h = pilot['x'][:,0]
    assert set(h)==set(np.arange(2,46.1,.5)) and set(query)=={'x','key','field'}
    ix = np.flatnonzero((h>=24)&(h%2==0))
    np.testing.assert_equal(pilot['lag'][ix]>0,y.astype(bool))
    x,f,keys = (np.concatenate([pilot[k],query[k]]) for k in ('x','field','key'))
    for k in ('key','field'):
        np.testing.assert_equal(ids[k],query[k])
    np.testing.assert_equal(ids['hour'],query['x'][:,0])
    rate = 2 if site=='Granada' else 4
    labels = np.maximum(0,(pilot['lag'].astype(int)+rate//2-1)//(rate//2))
    folds = np.unique(f,return_inverse=True)[1]%6
    n = len(labels)
    select = np.r_[ix,np.arange(n,len(x))]
    del pilot,query
    path = np.full((len(x),2*rate+1,4),np.nan)
    pin = projection['sites'][site]['file']
    with np.load(checked(last.HOME/'geometry'/(site+'_geometry.npz'),pin)) as archive:
        for v in np.unique(f):
            obs,arcs = archive['obs'+str(v)],archive['arcs'+str(v)]
            rows = np.flatnonzero(f==v)
            clock = obs[:,0].astype(int)
            pred = last.predecessor(clock,arcs)
            by_key = {k:i for i,k in enumerate(obs[:,1])}
            for hour in np.unique(x[rows,0]):
                loc = rows[x[rows,0]==hour]
                t = int(rate*hour)
                now = np.array([by_key[k] for k in keys[loc]])
                assert np.all(clock[now]==t)
                full = last.trails(now,pred,rate)
                left,right = clock.searchsorted([t-rate*2,t+1])
                # Reconstruct again using only detections in the two-hour window.
                short = arcs[(arcs[:,0]>=left)&(arcs[:,1]<right)]-left
                trimmed = last.predecessor(clock[left:right],short)
                np.testing.assert_equal(full,last.trails(now-left,trimmed,rate)+left)
                path[loc] = obs[full.T,2:]
            last.verify_motion(path[rows,::rate//2],x[rows])
    assert np.isfinite(path).all()
    scale = np.exp(.5*(x[:,15].astype(float)-x[:,13]))
    folds[n:] = 6
    return path,scale,labels,folds,select


def observations(site,projection,ids,y):
    path,scale,labels,folds,select = extract(site,projection,ids,y)
    n = len(labels)
    profiles = {}
    factors = {}
    for coarse,modes in [(False,('joint','pooled','gaussian','shape','motion')),(True,('coarse',))]:
        if coarse and path.shape[1]==5:
            profiles['coarse'] = profiles['joint']
            factors['coarse'] = factors['joint']
            continue
        step = 2 if coarse else 1
        series = np.empty((len(path),(path.shape[1]-1)//step,4))
        for ix in old.batches(len(path)):
            series[ix] = increments(path[ix,::step],scale[ix])
        stats = fold_stats(series[:n],labels,folds[:n])
        factors['coarse' if coarse else 'joint'] = stats
        raw = series[select]
        del series
        if not coarse:
            native = raw if raw.shape[1]==8 else np.repeat(raw,2,axis=1)
            profiles['steps'] = native.reshape(len(select),32)
        for mode in modes:
            z = np.full((len(select),7),np.nan)
            for k,block in enumerate(stats):
                rows = np.flatnonzero(folds[select]==k)
                for ix in old.batches(len(rows)):
                    use = rows[ix]
                    z[use] = evidence(raw[use],block,mode)
            assert np.isfinite(z).all()
            profiles[mode] = z
    out = HOME/(site+'_moments.npz')
    with out.open('xb') as f:
        np.savez(f,**factors)
    record = dict(delays=np.bincount(labels,minlength=5).tolist(),steps=path.shape[1]-1,moments=digest(out))
    print(site,record,flush=True)
    return profiles,record


def read(site,index,prior,anchor,issued,beta,projection):
    x,p,y,_,ids,_ = old.read(site,prior,anchor)
    packet = old.b.load(checked(last.HOME/(site+'.npz'),issued['sites'][site]['file']))
    for k in ids:
        np.testing.assert_equal(packet[k],ids[k])
    n = len(y)
    change = np.concatenate([old.design(x[ix],p[ix],index,'joint')@beta for ix in old.batches(n)])
    offset = expit(logit(p[:n])+.7*change.clip(-1.5,1.5))
    query = packet['pred'][:,list(packet['names']).index('link1058_position')]
    features,count = observations(site,projection,ids,y)
    return dict(features=features,count=count,n=n,y=y,p=p,r=offset,start=query,ids=ids)


def design(s,mode):
    raw = s['features'].get(mode,s['features']['joint'])
    z = np.column_stack((raw,raw*((s['p']-.1)/(s['p']+.1))[:,None]))
    return np.column_stack((z,s['features']['steps'])) if mode=='tree' else z


def fit(samples,mode):
    size = 14
    a = 16*np.eye(size)
    rhs = np.zeros(size)
    centers,queries,train,targets,weights = [],[],[],[],[]
    for s in samples.values():
        z = design(s,mode)
        n,r = s['n'],s['r']
        w = r*(1-r)
        center = w@z[:n]/w.sum()
        centers.append(center)
        z -= center
        if mode=='tree':
            train.append(np.round(z[:n],6))
            targets.append((s['y']-r)/np.maximum(w,.001))
            weights.append(s['weight']*w)
        else:
            a += s['weight']*(z[:n].T@(w[:,None]*z[:n]))
            rhs += s['weight']*(z[:n].T@(s['y']-r))
        queries.append(z[n:].copy())
    if mode=='tree':
        tree = HistGradientBoostingRegressor(max_iter=50,learning_rate=.08,max_leaf_nodes=15,
            min_samples_leaf=100,l2_regularization=16,max_bins=63,random_state=1062,early_stopping=False)
        tree.fit(np.vstack(train),np.concatenate(targets),sample_weight=np.concatenate(weights))
    else:
        beta = np.linalg.solve(a,rhs)
    for s,q in zip(samples.values(),queries,strict=True):
        change = tree.predict(np.round(q,6)) if mode=='tree' else q@beta
        change = change.clip(-1.5,1.5)
        s['pred'].append(expit(logit(s['start'])+.5*change))
        if mode=='joint':
            joint = s['pred'].pop()
            rotated = np.clip(s['start']+old.rotate(joint-s['start'],s['ids']),0,1)
            s['pred'].extend((expit(logit(s['start'])+change),rotated,joint))
    if mode=='tree':
        # Store only numeric splits for replay, no executable model pickle.
        nodes = [np.column_stack([stage[0].nodes[k] for k in
                 ('feature_idx','num_threshold','left','right','is_leaf','value')]) for stage in tree._predictors]
        return dict(tree=np.vstack(centers),root=tree._baseline_prediction,
                    splits=np.vstack(nodes),lengths=[len(tree_nodes) for tree_nodes in nodes])
    return {mode:np.vstack([beta,*centers])}


def issue(pin):
    freeze('frozen',pin)
    projection = json.loads(checked(last.HOME/'projected.json',PROJECTED).read_bytes())
    last.freeze('projection2',projection['lock'])
    prior = json.loads(checked(old.PILOT/'issued.json',old.PRIOR).read_bytes())
    anchor = json.loads(checked(old.PATHS/'issued.json',old.ANCHOR).read_bytes())
    earlier = json.loads(checked(old.HOME/'issued.json',seed.ISSUED).read_bytes())
    issued = json.loads(checked(last.HOME/'issued.json',ISSUED).read_bytes())
    beta = old.b.load(checked(old.HOME/'model.npz',earlier['model']))['joint']
    samples = {s:read(s,i,prior,anchor,issued,beta,projection) for i,s in enumerate(old.b.SITES)}
    largest = max(s['n'] for s in samples.values())
    for s in samples.values():
        s['weight'] = np.sqrt(largest/s['n'])
        s['pred'] = []
    fits = {key:z for k in FITS for key,z in fit(samples,k).items()}
    with (HOME/'model.npz').open('xb') as f:
        np.savez(f,**fits)
    sites = {}
    for site,s in samples.items():
        prob = np.column_stack(s['pred'])
        assert np.isfinite(prob).all() and prob.shape==(len(s['start']),len(NAMES))
        file = HOME/(site+'.npz')
        with file.open('xb') as f:
            np.savez(f,**s['ids'],pred=prob,names=NAMES)
        sites[site] = dict(pilot=s['n'],queries=len(prob),trajectory=s['count'],file=digest(file))
        print(site,sites[site],flush=True)
    freeze('frozen',pin)
    record = dict(study=1062,plan=PLAN,lock=pin,prior=ISSUED,projection=PROJECTED,
                  model=digest(HOME/'model.npz'),sites=sites,names=NAMES)
    print('Issued',old.save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
