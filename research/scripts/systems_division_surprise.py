"""954. Train an auxiliary next-step forecast without any split labels."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from scripts import systems_division_transitions as parent
from scripts import systems_division_renewal as b
from scripts import repeat_live_observation as observe
from scripts.systems_division_recalibration import assign
from scripts.systems_division_transitions import odds,corrections,observed
from scripts.systems_division_history import save

HOME = b.BASE/'2026-12-19-systems-division-surprise'
PLAN = '39d0926162d3c1ce2373f7caf8d9f0baf72fe2fa9ad176a1fb67c6e70f81f1e9'
PRIOR = '75b3807437686b8c3c805d298be729b52edcbb13fe3d11c56699ba1f2fb37003'
MODES = ('pooled','velocity','linear','mean','expected','state')
NAMES = tuple('surprise_'+k for k in (*MODES[:-1],'rotate','no_loss','local','order','levels','state'))
require = b.require


def previous(rel):
    return b.checked(parent.HOME/rel,b.manifest(parent.HOME/'SHA256SUMS',PRIOR)[rel])


def freeze(pin):
    require(__debug__,'Use Python checks')
    b.checked(Path('docs/systems_division_surprise_plan.md'),PLAN)
    for rel,value in b.manifest(HOME/'frozen.sha256',pin).items():
        b.checked(HOME/rel,value)
        b.checked(Path(rel).relative_to('repo'),value)
    parent.freeze(b.digest(previous('frozen.sha256')))


def step(seq):
    """Build the input from steps 1–3 only. Translation and scale cancel."""
    require(seq.shape==(len(seq),5,4) and np.isfinite(seq).all(),'Invalid history')
    delta = np.subtract(seq[:,:-1],seq[:,1:],dtype=float)
    xy = delta[:,:,2:]
    d = np.linalg.norm(xy,axis=2)
    total = d[:,1:].sum(1,keepdims=True)
    relative = np.divide(3*d,total,out=np.where(d>0,np.inf,0.),where=total>0)
    z = np.clip(np.dstack((delta[:,:,:2]/.15,np.log1p(relative))),-4.,4.)
    product = d[:,1:3]*d[:,2:4]
    dot = (xy[:,1:3]*xy[:,2:4]).sum(2)
    turns = np.divide(dot,product,out=np.zeros_like(dot),where=product>0)
    return np.c_[z[:,1:].reshape(-1,9),turns],z[:,0]


def design(x):
    shape = x[:,:9].reshape(-1,3,3)
    products = (shape*np.roll(shape,-1,axis=2)).reshape(-1,9)
    return np.c_[np.ones(len(x)),x,x*x,products]


def pretrain(x,y,f,h):
    """One sufficient-statistic matrix per fold, updated in chronological order."""
    require(len(x)==len(y)==len(f)==len(h) and y.shape[1]==3 and x.shape[1]==11,'Step axis')
    fold = np.searchsorted(np.unique(f),f)%3
    rows = np.flatnonzero((h>=24)&(h%2==0))
    stats = np.zeros((3,32,38))
    features = {key:np.full((len(rows),6),np.nan) for key in MODES}
    log = {}
    last = 0
    for start,stop in [(24,36),(36,48),(48,72)]:
        for j in range(3):
            add = np.flatnonzero((h>=last)&(h<start)&(fold==j))
            for begin in range(0,len(add),16384):
                ids = add[begin:begin+16384]
                z = design(x[ids])
                stats[j] += z.T@np.c_[z,y[ids],y[ids]**2]
        last = start
        for j in range(3):
            # Never subtract the held fold from a total that contained it.
            totals = stats[(j+1)%3]+stats[(j+2)%3]
            n = int(totals[0,0])
            require(n>0,'Missing training recordings')
            mu = totals[0,-6:-3]/n
            variance = np.maximum(1.e-6,totals[0,-3:]/n-mu**2)
            loc = np.flatnonzero((h[rows]>=start)&(h[rows]<stop)&(fold[rows]==j))
            ix = rows[loc]
            z = design(x[ix])
            fits = {}
            for size,key in [(12,'linear'),(32,'coef')]:
                gram = totals[:size,:size]+.001*n*np.diag(np.r_[0,np.ones(size-1)])
                fit = np.linalg.solve(gram,totals[:size,-6:])
                fits[key] = fit.tolist()
                a = z[:,:size]@fit
                center = a[:,:3]
                sd = np.sqrt(np.clip(a[:,3:]-center**2,.25*variance,4.*variance))
                residual = (y[ix]-center)/sd
                if size==12:
                    features['linear'][loc,:3] = residual
            scale = np.sqrt(variance)
            features['state'][loc,:3] = residual
            features['mean'][loc,:3] = (y[ix]-center)/scale
            features['expected'][loc,:3] = (center-mu)/scale
            features['pooled'][loc,:3] = (y[ix]-mu)/scale
            features['velocity'][loc,:3] = (y[ix]-x[ix,:3])/scale
            errors = {k:np.sum((y[ix]-prediction)**2,axis=0).tolist() for k,prediction in
                      [('pooled',mu),('velocity',x[ix,:3]),('learned',center)]}
            log[f'{start}_{j}'] = dict(n=n,held=len(ix),mu=mu.tolist(),var=variance.tolist(),
                                       errors=errors,**fits)
    for arr in features.values():
        arr[:,:3] = np.clip(arr[:,:3],-4.,4.)
        arr[:,3:] = arr[:,:3]**2
        require(np.isfinite(arr).all(),'Unissued auxiliary estimate')
    return features,log


def forecast(features,raw,lag,f,h,base):
    n = len(lag)
    require(np.array_equal(np.unique(h[:n]),np.arange(24,48,2)) and
            np.array_equal(np.unique(h[n:]),np.arange(48,72,2)),'Misaligned clock')
    naive,zero = corrections(raw,lag,f,None)
    log = {'zero':zero}
    forecasts = {}
    def adjust(s):
        return expit(odds(base)+odds(observed(s))-odds(observed(naive)))
    for mode in MODES:
        scores,log[mode] = corrections(raw,lag,f,features[mode])
        forecasts[mode] = adjust(scores)
    rotated = features['state'].copy()
    old_rank,new_rank = np.empty_like(base),np.empty_like(base)
    for ix in observe.images(f[n:],h[n:]):
        rotated[n+ix] = features['state'][n+np.roll(ix,1)]
        old,new = base[ix],forecasts['state'][ix]
        old_rank[ix] = assign(old,np.sort(new)[::-1])
        new_rank[ix] = assign(new,np.sort(old)[::-1])
    exchange,repeat = corrections(raw,lag,f,rotated)
    require(repeat==log['state'],'Rotation changed fit')
    forecasts.update(order=new_rank,levels=old_rank,rotate=adjust(exchange),local=observed(scores),
                     no_loss=adjust(np.c_[scores[:,0],naive[:,1]]))
    matrix = np.column_stack([forecasts[k.removeprefix('surprise_')] for k in NAMES])
    require(np.isfinite(matrix).all() and matrix.min()>=0 and matrix.max()<=1,'Invalid probabilities')
    return matrix,log


def read(site,transform):
    tag = 'history_'+site
    paths = json.loads(b.previous('inputs.json').read_text())['panels'][tag]['inputs']
    def fetch(k):
        filename = '2026-12-14-division-live-history/'+site+'/'+k+'.npz'
        packet = b.load(b.checked(b.BASE/filename,paths[filename]))
        keys = {'x','field','key'} | ({'lag'} if k=='pilot' else set())
        require(set(packet)==keys,'Unexpected measurement')
        return packet
    pilot,query = fetch('pilot'),fetch('query')
    lag = pilot['lag']
    n = len(lag)
    item = tag+'.npz'
    digest = b.manifest(parent.HISTORY/'SHA256SUMS',parent.SEQUENCE)[item]
    h = np.r_[pilot['x'][:,0],query['x'][:,0]]
    f = np.r_[pilot['field'],query['field']]
    require(np.array_equal(np.unique(h[:n]),np.arange(2,46.5,.5)) and
            np.array_equal(np.unique(h[n:]),np.arange(48,72,2)),'Clock')
    with np.load(b.checked(parent.HISTORY/item,digest),allow_pickle=False) as history:
        require(int(history['train_n'])==n and history['mask'][:,:5].all(),'Missing history')
        for k,r in [('hour',h),('key',np.r_[pilot['key'],query['key']]),('field',f)]:
            np.testing.assert_equal(history[k],r)
        seq = history['seq'][:,:5].copy()
    np.testing.assert_allclose(seq[:,0,:2],np.r_[pilot['x'][:,15:17],query['x'][:,15:17]],
                               atol=2.e-6,rtol=2.e-6)
    x,y = np.empty((len(h),11)),np.empty((len(h),3))
    for i in range(0,len(h),16384):
        part = slice(i,i+16384)
        x[part],y[part] = transform(seq[part])
    anchor = b.load(parent.previous(site+'.npz'))
    forward = b.load(parent.parent.previous(site+'.npz'))
    for packet in [anchor,forward]:
        for k,r in [('hour',h[n:]),('key',query['key']),('field',f[n:])]:
            np.testing.assert_equal(packet[k],r)
    np.testing.assert_equal(anchor['names'],parent.parent.NAMES)
    return x,y,f,h,lag[(h[:n]>=24)&(h[:n]%2==0)],forward['raw'],anchor


def issue(pin):
    freeze(pin)
    files = {}
    for site in b.SITES:
        x,y,f,h,lag,raw,anchor = read(site,step)
        rows = (h>=24)&(h%2==0)
        base = anchor['pred'][:,-1]
        features,models = pretrain(x,y,f,h)
        scores,heads = forecast(features,raw,lag,f[rows],h[rows],base)
        path = HOME/(site+'.npz')
        with path.open('xb') as stream:
            np.savez(stream,pred=scores,names=NAMES,base=base,residual=features['state'],
                     **{k:anchor[k] for k in ('key','hour','field','birth')})
        entry = dict(file=b.digest(path),pilot=len(lag),events=int((lag>0).sum()),
                     interruptions=int((lag<0).sum()),queries=len(base),frames=len(h)-len(base))
        print(site,entry,flush=True)
        files[site] = dict(**entry,auxiliary=models,heads=heads)
        del x,y,f,h,lag,raw,anchor,features,scores
    freeze(pin)
    for site,entry in files.items():
        b.checked(HOME/f'{site}.npz',entry['file'])
        require(entry['queries']==b.SITES[site][0],'Missing forecast')
    release = dict(study=954,sites=files,names=NAMES,prior=PRIOR,sequence=parent.SEQUENCE,lock=pin)
    print('Issued',save(HOME/'issued.json',release),flush=True)


if __name__=='__main__':
    issue(sys.argv[1])
