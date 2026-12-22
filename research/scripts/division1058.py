"""1058. Competing detections as evidence of track instability before division."""
import json
import sys
import numpy as np
from scipy.special import expit,logit
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import division1040 as old
from scripts import division1042 as last
from scripts.division1058_projection import HOME,PLAN,freeze,source
from scripts.systems_division_renewal import checked,digest

ISSUED = 'edda43ddc95b7fb089ada7bda272e67d865156bfa324358e64a011183e6084cc'
PROJECTED = '58f16ada2d15656e88930be6f34cf08a899c2315dbf46fad81d93ee7242e9c2e'
FITS = ('independent','eligible','position','latest','additive','tree','joint')
NAMES = ['link1058_'+k for k in (*FITS[:-1],'full','rotate')]+['link1058']


def predecessor(clock,arcs):
    a,b = arcs.T
    src,dest = np.where(clock[a]<=clock[b],np.array([a,b]),np.array([b,a]))
    use = clock[dest]==clock[src]+1
    src,dest = src[use],dest[use]
    unique = (np.bincount(src)[src]==1)&(np.bincount(dest)[dest]==1)
    pred = np.full(len(clock),-1)
    pred[dest[unique]] = src[unique]
    return pred


def links(a,b,i,j,mode):
    scale = .45*np.sqrt(np.median(a[:,2]))
    if mode=='eligible':
        a,b = a[i],b[j]
        i = j = np.arange(len(i))
    def embed(x):
        pos = x[:,:2]/scale
        return pos if mode=='position' else np.column_stack((pos,np.log(x[:,2:])/.35))
    k = np.exp(np.maximum(-40.,-.5*cdist(embed(a),embed(b),'sqeuclidean')))
    if mode=='independent':
        u,v = 1/(.03+k.sum(1)),1/(.03+k.sum(0))
        w = k*np.sqrt(u[:,None]*v)
    else:
        v = np.ones(len(b))
        for _ in range(8):
            u = 1/(.03+k@v)
            v = 1/(.03+k.T@u)
        w = k*u[:,None]*v
    weight = w[i,j]
    # Enrolled paths are disjoint, so removing all their links together
    # affects only the intended entry in each enrolled row and column.
    w[i,j] = 0.
    return np.column_stack((-np.log(k[i,j])/8,weight,-np.log(weight)/8,
                            .03*u[i],.03*v[j],w.max(1)[i],w.max(0)[j]))


def trails(now,pred,rate):
    paths = [now]
    for _ in range(2*rate):
        step = pred[paths[-1]]
        assert (step>=0).all() and len(np.unique(step))==len(step)
        paths.append(step)
    return np.asarray(paths)


def verify_motion(seq,x):
    shape = np.log(seq[:,:,2:])
    scale = np.exp(.5*(x[:,15]-x[:,13]))
    speed = np.linalg.norm(np.diff(seq[:,:,:2],axis=1),axis=2)/scale[:,None]
    net = np.linalg.norm(seq[:,0,:2]-seq[:,-1,:2],axis=1)/scale
    columns = np.c_[shape[:,0],shape[:,0]-shape[:,1],shape[:,0]-shape[:,-1],
                    speed[:,0],speed[:,1:].mean(1),net]
    np.testing.assert_allclose(columns,np.c_[x[:,15:21],x[:,23:26]],atol=2.e-6,rtol=2.e-6)


def measure(obs,arcs,rate,x,key,rows,features):
    clock = obs[:,0].astype(int)
    index = {k:i for i,k in enumerate(obs[:,1])}
    pred = predecessor(clock,arcs)
    samples = expanded = 0
    for hour in np.unique(x[rows,0]):
        ids = rows[x[rows,0]==hour]
        t = int(hour*rate)
        current = np.array([index[k] for k in key[ids]])
        assert np.all(clock[current]==t)
        paths = trails(current,pred,rate)
        # Rebuild predecessors after deleting all links outside these two hours.
        keep = (clock[arcs[:,0]]>=t-2*rate)&(clock[arcs[:,1]]<=t)
        brief = predecessor(clock[:clock.searchsorted(t+1)],arcs[keep])
        np.testing.assert_equal(paths,trails(current,brief,rate))
        intervals = paths[::rate//2].T
        verify_motion(obs[intervals,2:],x[ids])
        series = {k:[] for k in features}
        for step in range(4):
            start = t-(step+1)*rate//2
            left,mid,end,stop = clock.searchsorted([start,start+1,start+rate//2,start+rate//2+1])
            a,b = obs[left:mid,2:],obs[end:stop,2:]
            i,j = intervals[:,step+1]-left,intervals[:,step]-end
            for k in features:
                series[k].append(links(a,b,i,j,k))
            samples += 1
            expanded += int(len(a)>len(ids) or len(b)>len(ids))
        for k,history in series.items():
            previous = np.array(history[1:])
            features[k][ids] = np.hstack((history[0],previous.mean(0),previous.std(0),history[0]-history[1]))
    return samples,expanded


def observations(site,ids,y,projection):
    files = source(site)
    def fetch(k):
        file = '2026-12-14-division-live-history/'+site+'/'+k+'.npz'
        return old.b.load(checked(old.b.BASE/file,files[file]))
    pilot,query = fetch('pilot'),fetch('query')
    h = pilot['x'][:,0]
    assert max(h)==46 and set(query)=={'x','key','field'}
    ix = np.flatnonzero((h>=24)&(h%2==0))
    np.testing.assert_equal(pilot['lag'][ix]>0,y.astype(bool))
    x,f,keys = (np.concatenate([pilot[k][ix],query[k]]) for k in ('x','field','key'))
    for k in ('key','field'):
        np.testing.assert_equal(ids[k],query[k])
    np.testing.assert_equal(ids['hour'],query['x'][:,0])
    features = {k:np.full((len(x),28),np.nan) for k in ('joint','independent','eligible','position')}
    count = np.zeros(2,dtype=int)
    rate = 2 if site=='Granada' else 4
    pin = projection['sites'][site]['file']
    with np.load(checked(HOME/'geometry'/(site+'_geometry.npz'),pin)) as archive:
        for index,v in enumerate(np.unique(f)):
            obs,arcs = archive['obs'+str(v)],archive['arcs'+str(v)]
            count += measure(obs,arcs,rate,x,keys,np.flatnonzero(f==v),features)
            if (index+1)%50==0:
                print(site,index+1,count.tolist(),flush=True)
    assert all(np.isfinite(z).all() for z in features.values())
    return features,count.tolist()


def read(site,index,prior,anchor,issued,beta,projection):
    x,p,y,_,ids,_ = old.read(site,prior,anchor)
    packet = old.b.load(checked(last.HOME/(site+'.npz'),issued['sites'][site]['file']))
    for k in ids:
        np.testing.assert_equal(packet[k],ids[k])
    n = len(y)
    change = np.concatenate([old.design(x[ix],p[ix],index,'joint')@beta for ix in old.batches(n)])
    offset = expit(logit(p[:n])+.7*change.clip(-1.5,1.5))
    query = packet['pred'][:,list(packet['names']).index('crossover1042_start')]
    features,count = observations(site,ids,y,projection)
    return dict(features=features,count=count,n=n,y=y,p=p,r=offset,start=query,ids=ids)


def design(s,mode):
    raw = s['features'].get(mode,s['features']['joint'])
    if mode=='additive':
        return raw.copy()
    if mode=='latest':
        raw = raw[:,:7]
    return np.column_stack((raw,raw*((s['p']-.1)/(s['p']+.1))[:,None]))


def fit(samples,mode):
    size = {'latest':14,'additive':28}.get(mode,56)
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
            min_samples_leaf=100,l2_regularization=16,max_bins=63,random_state=1058,early_stopping=False)
        tree.fit(np.vstack(train),np.concatenate(targets),sample_weight=np.concatenate(weights))
    else:
        beta = np.linalg.solve(a,rhs)
    for s,q in zip(samples.values(),queries,strict=True):
        change = tree.predict(np.round(q,6)) if mode=='tree' else q@beta
        change = change.clip(-1.5,1.5)
        s['pred'].append(expit(logit(s['start'])+.35*change))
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
    projection = json.loads(checked(HOME/'projected.json',PROJECTED).read_bytes())
    freeze('projection2',projection['lock'])
    prior = json.loads(checked(old.PILOT/'issued.json',old.PRIOR).read_bytes())
    anchor = json.loads(checked(old.PATHS/'issued.json',old.ANCHOR).read_bytes())
    earlier = json.loads(checked(old.HOME/'issued.json',last.ISSUED).read_bytes())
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
        sites[site] = dict(pilot=s['n'],queries=len(prob),intervals=s['count'][0],expanded=s['count'][1],file=digest(file))
        print(site,sites[site],flush=True)
    freeze('frozen',pin)
    record = dict(study=1058,plan=PLAN,lock=pin,prior=ISSUED,projection=PROJECTED,
                  model=digest(HOME/'model.npz'),sites=sites,names=NAMES)
    print('Issued',old.save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
