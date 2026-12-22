"""Study 1068. A library of contrasting pilot outcomes from the same image."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,logit
from scipy.spatial.distance import cdist
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import division1040 as old
from scripts import division1042 as seed
from scripts import division1058 as origin
from scripts import division1062 as last
from scripts.systems_division_renewal import checked,digest,manifest

HOME = old.b.BASE/'2026-12-21-division-1068'
PLAN = '74df4fc7c5ff8a00d47fe23782c805dd2d7eb05638432cd134478b8d61a8a1ea'
ISSUED = '8893158d8176c5c5790adf7b4b8eb2788d834e9286ada40cbebf31cb2e21876f'
BANK = {1049:'c92da185879ddf172faf3e417c3c30171acc4c13bfef99827540bbeb7aaf1c61',
        1058:'b53a535fd11b5a43c204365e65df6448ff802ddcde4a92ef11f0f99dc8a9f177',1062:ISSUED}
PROJECTED = last.PROJECTED
FITS = ('far','positive','negative','linear','tree','joint')
NAMES = ['pairs1068_'+k for k in (*FITS[:-1],'full','rotate','clip')]+['pairs1068']


def freeze(key,pin):
    assert __debug__
    for rel,value in manifest(HOME/(key+'.sha256'),pin).items():
        checked(HOME/rel,value)
        checked(Path(rel).relative_to('repo'),value)
    checked(Path('docs/division1068_plan.md'),PLAN)


def describe(path,scale):
    steps = last.increments(path,scale)
    if steps.shape[1]==4:
        steps = np.repeat(steps,2,axis=1)
    velocity = steps[:,:,2:]
    speed = np.linalg.norm(velocity,axis=2)
    unit = velocity/np.sqrt(1+speed**2)[:,:,None]
    alignment = (unit[:,1:]*unit[:,:-1]).sum(2)
    history = np.dstack((steps[:,:,:2],speed,np.pad(alignment,((0,0),(0,1)))))
    return np.c_[history.reshape(len(steps),32),np.log(path[:,0,2]/scale**2),np.log(path[:,0,3])]


def choose(x,field,hour,event):
    pairs = []
    for ids in old.images(field,hour):
        pool = ids[event[ids]==0]
        if len(pool):
            for i in ids[event[ids]>0]:
                distance = ((x[pool]-x[i])**2).sum(1)
                pairs.append((i,pool[distance.argmin()],pool[distance.argmax()]))
    n = min(len(pairs),24)
    assert n>0
    return np.array(pairs)[(2*np.arange(n)+1)*len(pairs)//(2*n)]


def contrast(x,prototypes,mode):
    if mode=='linear':
        return x
    def kernel(target):
        return 3*np.exp(-cdist(x,target,'sqeuclidean')/(2*x.shape[1]))
    positive = kernel(prototypes[:,0])
    if mode=='positive':
        return positive
    negative = kernel(prototypes[:,2 if mode=='far' else 1])
    return negative if mode=='negative' else positive-negative


def observations(site,projection,ids,y):
    path,scale,labels,_,select = last.extract(site,projection,ids,y)
    sources = origin.source(site)
    name = '2026-12-14-division-live-history/'+site+'/pilot.npz'
    with np.load(checked(old.b.BASE/name,sources[name])) as pilot:
        h = pilot['x'][:,0]
        early = np.flatnonzero((h<=22)&(h%2==0))
        fields = pilot['field'][early]
    def features(rows):
        return np.vstack([describe(path[rows[ix]],scale[rows[ix]]) for ix in old.batches(len(rows))])
    library = features(early)
    center,sd = library.mean(0),library.std(0).clip(.1)
    library = ((library-center)/sd).clip(-4,4)
    indices = choose(library,fields,h[early],labels[early])
    x = ((features(select)-center)/sd).clip(-4,4)
    assert len(x)==len(y)+len(ids['key'])
    print(site,len(early),len(indices),flush=True)
    file = HOME/(site+'_library.npz')
    with file.open('xb') as f:
        np.savez(f,center=center,scale=sd,rows=early[indices],pairs=library[indices])
    return x,library[indices],dict(size=len(early),pairs=len(indices),library=digest(file))


def read(site,index,prior,anchor,beta,projection):
    x,p,y,_,ids,_ = old.read(site,prior,anchor)
    n = len(y)
    change = np.concatenate([old.design(x[ix],p[ix],index,'joint')@beta for ix in old.batches(n)])
    offset = expit(logit(p[:n])+.7*change.clip(-1.5,1.5))
    bank = []
    for study,pin in BANK.items():
        folder = old.b.BASE/f'2026-12-21-division-{study}'
        receipt = json.loads(checked(folder/'issued.json',pin).read_bytes())
        packet = old.b.load(checked(folder/(site+'.npz'),receipt['sites'][site]['file']))
        for k in ids:
            np.testing.assert_equal(packet[k],ids[k])
        if study==1058:
            start = packet['pred'][:,list(packet['names']).index('link1058_position')]
        bank.append(packet['pred'])
    previous = np.column_stack(bank)
    assert previous.shape==(len(start),27)
    features,pairs,count = observations(site,projection,ids,y)
    return dict(x=features,pairs=pairs,count=count,n=n,y=y,p=p,r=offset,start=start,ids=ids,
                bounds=(previous.min(1),previous.max(1)))


def design(s,prototypes,mode):
    x = s['x']
    width = x.shape[1] if mode=='linear' else len(prototypes)
    z = np.empty((len(x),2*width+(x.shape[1] if mode=='tree' else 0)))
    for rows in old.batches(len(x)):
        raw = contrast(x[rows],prototypes,mode)
        p = s['p'][rows,None]
        z[rows,:width] = raw
        z[rows,width:2*width] = raw*((p-.1)/(p+.1))
    if mode=='tree':
        z[:,2*width:] = x
    return z


def fit(samples,mode):
    prototypes = np.concatenate([s['pairs'] for s in samples.values()])
    size = 68 if mode=='linear' else 2*len(prototypes)
    a = 32*np.eye(size)
    rhs = np.zeros(size)
    centers,queries,train,targets,weights = [],[],[],[],[]
    for s in samples.values():
        z = design(s,prototypes,mode)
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
            min_samples_leaf=100,l2_regularization=16,max_bins=63,random_state=1068,early_stopping=False)
        tree.fit(np.vstack(train),np.concatenate(targets),sample_weight=np.concatenate(weights))
    else:
        beta = np.linalg.solve(a,rhs)
    for s,q in zip(samples.values(),queries,strict=True):
        change = tree.predict(np.round(q,6)) if mode=='tree' else q@beta
        change = change.clip(-1.5,1.5)
        s['pred'].append(expit(logit(s['start'])+.6*change))
        if mode=='joint':
            joint = s['pred'].pop()
            rotated = np.clip(s['start']+old.rotate(joint-s['start'],s['ids']),0,1)
            s['pred'].extend((expit(logit(s['start'])+change),rotated,np.clip(joint,*s['bounds']),joint))
    if mode=='tree':
        # Store only numeric splits for replay, no executable model pickle.
        nodes = [np.column_stack([stage[0].nodes[k] for k in
                 ('feature_idx','num_threshold','left','right','is_leaf','value')]) for stage in tree._predictors]
        return dict(tree=np.vstack(centers),root=tree._baseline_prediction,
                    splits=np.vstack(nodes),lengths=[len(tree_nodes) for tree_nodes in nodes])
    return {mode:np.vstack([beta,*centers])}


def issue(pin):
    freeze('frozen',pin)
    projection = json.loads(checked(origin.HOME/'projected.json',PROJECTED).read_bytes())
    origin.freeze('projection2',projection['lock'])
    prior = json.loads(checked(old.PILOT/'issued.json',old.PRIOR).read_bytes())
    anchor = json.loads(checked(old.PATHS/'issued.json',old.ANCHOR).read_bytes())
    earlier = json.loads(checked(old.HOME/'issued.json',seed.ISSUED).read_bytes())
    beta = old.b.load(checked(old.HOME/'model.npz',earlier['model']))['joint']
    samples = {s:read(s,i,prior,anchor,beta,projection) for i,s in enumerate(old.b.SITES)}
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
    record = dict(study=1068,plan=PLAN,lock=pin,prior=ISSUED,projection=PROJECTED,bank=BANK,
                  model=digest(HOME/'model.npz'),sites=sites,names=NAMES)
    print('Issued',old.save(HOME/'issued.json',record),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
