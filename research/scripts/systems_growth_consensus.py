"""974. Find residual changes useful across independent out-of-fold references."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.ensemble import HistGradientBoostingRegressor
from scripts import systems_growth_edges_score as prior
from scripts.systems_growth_transport import unique

base = prior.base
OUT = base.ROOT/'analyses/2026-12-19-systems-growth-consensus'
PARENT = 'b5d16da4a70dbcef49dac62d84aa06613e975b4f6294929f95891c78b7c2ca3b'
PLAN = '94e8465daa9e26141bafb08f9894fc6624f31427d3c896599b1443888f5b0cd4'
NAMES = ['core974','grid974','boost974','mean974','pooled974','no_context974',
         'no_experts974','direct974','consensus974']
INCLUDE = np.ones((4,34),bool)
INCLUDE[1,18:] = False
INCLUDE[2,6:18] = False


def split(rows):
    # A plate can span several pairs, so remove it completely after assigning pairs.
    keys = ['site','experiment','plate']
    plate = rows.groupby(keys).ngroup().to_numpy()
    fold = rows.pair.map(lambda k:int(hashlib.sha256(('974/'+k).encode()).hexdigest()[:16],16)%4)
    for k in range(4):
        test = np.flatnonzero(fold==k)
        train = np.flatnonzero(~np.isin(plate,plate[test])&(fold!=k))
        a,b = rows.iloc[train],rows.iloc[test]
        if a.site.nunique()!=2 or b.site.nunique()!=2:
            raise ValueError('Insufficient development coverage')
        assert set(a.pair).isdisjoint(b.pair) and set(plate[train]).isdisjoint(plate[test])
        yield train,test


def balance(rows):
    by_site = rows.groupby('site').pair.transform('nunique')
    by_pair = rows.groupby(['site','pair']).pair.transform('size')
    w = .5/(by_pair*by_site).to_numpy()
    np.testing.assert_allclose(w.sum(),1.)
    return w


def network(train,test,y,w,seed,steps=(900,1050,1200)):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = nn.Sequential(nn.Linear(train.shape[1],96),nn.SiLU(),nn.Linear(96,64),
                          nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,1))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps[-1],eta_min=.00005)
    a,b,q = [torch.as_tensor(v,dtype=torch.float32) for v in (train,y,test)]
    estimates = []
    for step in range(1,steps[-1]+1):
        ids = rng.choice(len(y),512,p=w)
        loss = nn.functional.smooth_l1_loss(model(a[ids])[:,0],b[ids],beta=.1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        schedule.step()
        if step in steps:
            with torch.no_grad():
                estimates.append(model(q)[:,0].numpy())
    return np.mean(estimates,axis=0,dtype=np.float64)


def references(rows,x,y,width):
    n = len(rows)
    assert len(y)==n and np.isfinite(x).all()
    dev = np.full((n,3),np.nan)
    receiving,folds = [],{}
    for k,(train,val) in enumerate(split(rows)):
        w = balance(rows.iloc[train])
        idx = np.r_[val,n:len(x)]
        a = x[train]
        lo,mid,hi = np.quantile(a,[.25,.5,.75],axis=0)
        q,t = [np.arcsinh((z-mid)/np.maximum(1.,hi-lo)) for z in (x[idx],a)]
        heads = []
        for m in (width,x.shape[1]):
            preds = [network(t[:,:m],q[:,:m],y[train],w,seed) for seed in (9740,9741)]
            heads.append(np.mean(preds,0))
        tree = HistGradientBoostingRegressor(loss='absolute_error',learning_rate=.05,
               max_iter=130,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=2.,
               early_stopping=False,random_state=9742)
        tree.fit(t,y[train],sample_weight=len(w)*w)
        heads.append(tree.predict(q))
        p = x[idx,84,None]+10.*np.column_stack(heads)
        assert np.isnan(dev[val]).all()
        dev[val] = p[:len(val)]
        receiving.append(p[len(val):])
        folds['train'+str(k)] = train
        folds['validation'+str(k)] = val
        print('Held pairs',k,len(train),len(val),flush=True)
    preds = np.vstack([dev,np.mean(receiving,axis=0)])
    assert np.isfinite(preds).all()
    return preds,np.stack(receiving),folds


def design(x,singles,context,forecasts):
    s = x[:,84]
    a,b,c = forecasts.T
    low,high = singles.T
    first = np.column_stack([np.ones(len(s)),(s-65)/35,(s-95)/10,
                             (low-65)/35,(high-100)/20,high>110]).clip(-2,2)
    disagreement = np.column_stack([(a-b)/5,(c-b)/5,((a+b+c)/3-s)/5]).clip(-2,2)
    history = context.clip(-2,2)
    return np.column_stack([first,*[disagreement*first[:,[k]] for k in (0,1,2,5)],
                            history,history*first[:,[1]]]).clip(-2,2)


def objective(z,errors,w,site,robust):
    """Unchanged reference losses are subtracted before stressing the worst group."""
    prob = 2*w[:,None]*np.column_stack([~site,site])
    original = np.sqrt(1.+errors**2)
    def evaluate(beta):
        d = z@beta
        r = errors+d[:,None]
        h = np.sqrt(1.+r*r)
        excess = prob.T@(h-original)
        if robust:
            risk = .02*(logsumexp(excess/.02)-np.log(excess.size))
            weights = softmax(excess/.02)
        else:
            risk = excess.mean()
            weights = np.full_like(excess,1./excess.size)
        slope = ((prob@weights)*(r/h)).sum(1)
        value = risk+.03*(beta@beta)+.02*(w@(d*d))
        return value,z.T@(slope+.04*w*d)+.06*beta
    return evaluate


def solve(z,errors,w,site,robust):
    obj = objective(z,errors,w,site,robust)
    fit = minimize(obj,np.zeros(z.shape[1]),method='BFGS',jac=True,
                   options={'gtol':1.e-9,'maxiter':200})
    assert np.linalg.norm(obj(fit.x)[1],np.inf)<1.e-7
    return fit.x


def archives():
    sources = {}
    pin = PARENT
    for slug in ('edges','covariance','geometry','interactions','transfer','contextual',
                 'factors','heterogeneity','susceptibility','surface'):
        folder = OUT.with_name('2026-12-19-systems-growth-'+slug)/'issued'
        file = folder/'issued.json'
        assert base.digest(file)==pin
        record = json.loads(file.read_text())
        sources[record['study']] = folder,record['files']
        pin = record['parent']
    return sources


def packet(site,phase,sources):
    rows,raw,y,x,offset,_ = prior.src.source.data(site,phase)
    n = len(y)
    r = base.roster(site,phase)
    filename = site+'_'+phase+'.npz'
    blocks = []
    for k in (891,951,956,968):
        folder,hashes = sources[k]
        path = folder/filename
        assert base.digest(path)==hashes[filename]
        with np.load(path) as f:
            np.testing.assert_array_equal(f['ids'],r.center)
            np.testing.assert_array_equal(f['support'],rows.center.iloc[:n])
            if k!=891:
                np.testing.assert_array_equal(f['start'],x[:,84])
                if k==951:
                    count = f['donors']
                np.testing.assert_array_equal(f['donors'],count)
            blocks.append(f['pair'] if k==891 else f['features'][-1])
    pair,geometry,covariance,edge = blocks
    signals = np.column_stack([geometry[:,[2,1]],covariance[:,[4,3]],edge[:,[10,1,6]]])/10.
    context = np.column_stack([signals,np.log1p(count)-3.])
    return r,np.column_stack([x,*blocks]),offset,context,np.sort(raw[n:,:,1],axis=1),count,pair.shape[1]


def issue():
    torch.set_num_threads(1)
    assert __debug__ and base.digest(Path('docs/systems_growth_consensus_plan.md'))==PLAN
    banks = prior.load(PARENT)
    sources = archives()
    blocks = [packet(s,k,sources) for k in ('development','held') for s in ('FF','FG')]
    frames,tables,responses,context,singles,counts,widths = zip(*blocks)
    assert len(set(widths))==1
    for dev,held in zip(frames[:2],frames[2:],strict=True):
        base.separate(dev,held)
    rows = pd.concat(frames[:2],ignore_index=True)
    x = np.vstack(tables)
    y = np.concatenate(responses[:2])
    n = len(y)
    assert n==46870 and len(x)==62017
    pred,receiving,folds = references(rows,x,y,88+widths[0])
    z = design(x,np.vstack(singles),np.vstack(context),pred)
    ref = np.column_stack([pred,pred.mean(1)])
    errors = ref[:n]-(x[:n,[84]]+10*y[:,None])
    site = rows.site.eq('FG').to_numpy()
    w = balance(rows)
    coefficients = np.zeros_like(INCLUDE,dtype=float)
    for j,use in enumerate(INCLUDE):
        coefficients[j,use] = solve(z[:n,use],errors,w,site,j!=0)
    movement = z[n:]@coefficients.T
    dest = OUT/'issued'
    dest.mkdir()
    np.savez(dest/'training.npz',ids=rows.center.to_numpy(),pred=pred,receiving=receiving,
             features=z,beta=coefficients,**folds)
    files = {'training.npz':base.digest(dest/'training.npz')}
    first = 0
    for s,frame,count in zip(('FF','FG'),frames[2:],counts[2:],strict=True):
        r,labels,p = banks[s]
        np.testing.assert_array_equal(r.center,frame.center)
        take = slice(first,first+len(frame))
        first += len(frame)
        anchor = prior.src.anchor(labels,p,count)
        forecasts,d = ref[n:][take],movement[take]
        new = np.column_stack([forecasts,anchor[:,None]+d[:,:3],
                               forecasts[:,-1]+d[:,-1],anchor+d[:,-1]])
        unique(np.column_stack([p,new]))
        assert new.shape==(len(r),9) and np.isfinite(new).all()
        file = s+'.npz'
        np.savez(dest/file,ids=r.center.to_numpy(),names=NAMES,values=new,anchor=anchor)
        files[file] = base.digest(dest/file)
        print(s,'change',np.quantile(d[:,-1],[.1,.5,.9]),flush=True)
    receipt = dict(study=974,plan=PLAN,code=base.digest(Path(__file__)),files=files,parent=PARENT,
                   history=prior.src.grid.HISTORY,numpy=np.__version__,torch=torch.__version__)
    path = dest/'issued.json'
    path.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(base.digest(path),flush=True)


if __name__=='__main__':
    issue()
