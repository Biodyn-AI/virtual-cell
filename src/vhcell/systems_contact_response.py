"""Study 749. Promoter-to-distal transfer across held chromosomes."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize
import torch
from torch import nn
from xgboost import XGBRegressor

MODES = ('coupled','none','degree','shifted','rotated','inclusive','unshared')
NETS = tuple('distal_net'+('' if k=='coupled' else '_'+k) for k in MODES)
CONTROLS = ('distal_neighbors','distal_neighbors_none','distal_neighbors_shifted',
            'distal_ridge','distal_boost','distal_ridge_none','distal_boost_none')
LOCAL = ('zero','training_median','distal_neighbors_none','distal_ridge_none','distal_boost_none')
STACKS = {label.replace('_net',''):(label,*LOCAL) for label in NETS}
STACKS['distal_conventional'] = ('zero','training_median','distal_neighbors','distal_ridge','distal_boost')
NAMES = (*STACKS,*NETS,*CONTROLS)
BASE = (*NETS,*CONTROLS,'training_median')
SEEDS = (749,1749)
EPOCHS = 14
TREES = 72


@dataclass(frozen=True)
class Inputs:
    general: np.ndarray
    promoter: np.ndarray
    paired: np.ndarray
    shifted: np.ndarray
    inclusive: np.ndarray
    degree: np.ndarray
    shift_degree: np.ndarray
    incl_degree: np.ndarray
    processing: np.ndarray
    lifetime: np.ndarray
    minutes: np.ndarray
    fold: np.ndarray


def standard(x,train):
    """Only finite training values set the origin and scale."""
    rows = x[train]
    ok = np.isfinite(rows)
    n = np.maximum(1,ok.sum(0))
    mean = np.where(ok,rows,0.).sum(0)/n
    sd = np.sqrt((np.where(ok,rows-mean,0.)**2).sum(0)/n)
    z = np.where(np.isfinite(x),x-mean,0.)
    return np.divide(z,sd,where=sd>1.e-7,out=np.zeros_like(z)).clip(-5.,5.)


def unit(x):
    norm = np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0.)


def binding(promoter,train,counts):
    support = (promoter[train]>0).sum(0)
    weights = np.log((train.sum()+16.)/(support+16.)).clip(.25,4.)
    return unit(np.log1p(counts.astype(np.float32))*weights.astype(np.float32))


def variant(x,train,name):
    if name not in MODES:
        raise ValueError('Unknown contact layer')
    if name=='none':
        return np.zeros_like(x.degree,dtype=float),np.zeros_like(x.promoter,dtype=np.float32)
    matrix,degree = x.paired,x.degree
    if name=='shifted':
        matrix,degree = x.shifted,x.shift_degree
    if name=='inclusive':
        matrix,degree = x.inclusive,x.incl_degree
    z = standard(degree,train)
    if name=='degree':
        return z,np.zeros_like(x.promoter,dtype=np.float32)
    if name=='rotated':
        # No shuffling across folds. Leave singleton groups unchanged.
        bucket = np.floor(2*np.log2(1.+(matrix>0).sum(1))).astype(int)
        order = np.arange(len(matrix))
        for group in np.unique(x.fold):
            for level in np.unique(bucket[bucket>0]):
                rng = np.random.default_rng([749,int(group),int(level)])
                ids = rng.permutation(np.flatnonzero((x.fold==group)&(bucket==level)))
                order[ids] = np.roll(ids,1)
        matrix = matrix[order]
    return z,binding(x.promoter,train,matrix)


def attenuation(x):
    if (np.any(x.processing<=0) or np.any(x.lifetime<=0) or np.any(x.minutes<=0)
            or not all(np.isfinite(v).all() for v in (x.processing,x.lifetime,x.minutes))):
        raise ValueError('Invalid time or rate')
    elapsed = np.maximum(0.,x.minutes[None,:]-x.processing[:,None])
    return 1.-.75*np.exp2(-elapsed/x.lifetime[:,None])


def neighbors(general,p,q,train,y,median,scale,chunk=128,local=None):
    """Kernel over observed training promoters. A distal query changes only its own row."""
    query = np.flatnonzero(~train)
    chosen = np.arange(len(query)) if local is None else np.flatnonzero((p[query]!=q[query]).any(1))
    out = np.empty((len(query),len(median))) if local is None else local.copy()
    ok = np.isfinite(y[train])
    delta = np.where(ok,y[train]-median,0.).clip(-4*scale,4*scale)
    a,b = p[train].T,general[train].T
    for start in range(0,len(chosen),chunk):
        take = chosen[start:start+chunk]
        ids = query[take]
        sim = .72*(q[ids]@a)+.28*(general[ids]@b)
        np.maximum(sim,0.,out=sim)
        np.power(sim,12,out=sim)
        weights = sim.astype(float,copy=False)
        out[take] = median+(weights@delta)/(1.+weights@ok)
    return out


class Distal(nn.Module):
    """The same TF weights can support distant and local evidence."""
    def __init__(self,width,factors,clocks,unshared):
        super().__init__()
        self.general = nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Dropout(.15))
        self.factor = nn.Linear(factors,32,bias=False)
        self.gate = nn.Linear(48+32*2,32)
        self.context = nn.Sequential(nn.Linear(48+32*4,64),nn.SiLU(),nn.Dropout(.15))
        self.offset = nn.Linear(48,clocks)
        self.response = nn.Linear(64,clocks)
        self.distant = nn.Linear(factors,32,bias=False) if unshared else self.factor

    def forward(self,x,p,d,lag):
        base = self.general(x)
        here = self.factor(p)
        there = self.distant(d)
        novel = self.distant(d*(p==0))
        strength = torch.sigmoid(self.gate(torch.cat((base,here,there),1)))
        hidden = self.context(torch.cat((base,here,strength*there,strength*novel,here*there),1))
        return self.offset(base)+lag*self.response(hidden)


def network(kind,g,p,d,lag,train,y,median,scale,seeds,epochs):
    # The normalized TF vectors have unit length. Restore the natural scale
    # expected by a randomly initialized projection without a per-row degree effect.
    norm = np.sqrt(float(p.shape[1]))
    x,local,far,gain = [torch.as_tensor(z,dtype=torch.float32) for z in (g,p*norm,d*norm,lag)]
    target = y[train]
    ok = np.isfinite(target)
    truth = torch.tensor(np.where(ok,(target-median)/scale,0.),dtype=torch.float32)
    weight = torch.tensor(ok*len(target)/ok.sum(0),dtype=torch.float32)
    fit_ids = torch.as_tensor(np.flatnonzero(train))
    held = torch.as_tensor(np.flatnonzero(~train))
    estimates = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = Distal(g.shape[1],p.shape[1],y.shape[1],kind=='unshared')
        optimizer = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.04)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0003)
        for _ in range(epochs):
            model.train()
            for batch in torch.randperm(len(target)).split(512):
                idx = fit_ids[batch]
                pred = model(x[idx],local[idx],far[idx],gain[idx])
                loss = (torch.sqrt((pred-truth[batch]).square()+.08**2)*weight[batch]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                optimizer.step()
            scheduler.step()
        model.eval()
        with torch.no_grad():
            forecasts = model(x[held],local[held],far[held],gain[held]).numpy()
            estimates.append(median+scale*forecasts)
    return np.mean(estimates,axis=0)


def conventional(features,train,y,median,scale,trees,guard):
    # Do not materialize multiple full-width floating-point copies of both TF maps.
    z = np.empty(features.shape,dtype=np.float32)
    for start in range(0,features.shape[1],64):
        block = slice(start,start+64)
        z[:,block] = standard(features[:,block].astype(float),train)
    fields = z[train].astype(float)
    v = np.where(np.isfinite(y[train]),y[train]-median,0.).clip(-4*scale,4*scale)
    gram = fields.T@fields+.35*len(fields)*np.eye(z.shape[1])
    ridge = median+z[~train]@np.linalg.solve(gram,fields.T@v)
    del fields,gram
    boosted = np.empty_like(ridge)
    for j in range(y.shape[1]):
        guard()
        measured = train&np.isfinite(y[:,j])
        learner = XGBRegressor(n_estimators=trees,objective='reg:absoluteerror',tree_method='hist',
            max_depth=4,max_bin=48,min_child_weight=32,learning_rate=.07,subsample=.85,
            colsample_bytree=.55,n_jobs=1,random_state=749+j)
        boosted[:,j] = learner.fit(z[measured],y[measured,j]).predict(z[~train])
    return ridge,boosted


def fit(x,y,train,seeds=SEEDS,epochs=EPOCHS,trees=TREES,guard=lambda:None):
    if (train.dtype!=bool or train.shape!=(len(y),) or train.all() or np.isinf(y).any()
            or np.isfinite(y[~train]).any() or np.any(np.isfinite(y[train]).sum(0)<2)
            or set(x.fold[train])&set(x.fold[~train])):
        raise ValueError('Unmasked response, split chromosome group or missing clock')
    median = np.nanmedian(y[train],axis=0)
    scale = np.maximum(.025,np.nanmedian(abs(y[train]-median),axis=0))
    general = standard(x.general,train)
    p = binding(x.promoter,train,x.promoter)
    lag = attenuation(x)
    out = {'training_median':np.broadcast_to(median,(int((~train).sum()),len(median)))}
    columns = unit(general).astype(np.float32)
    out['distal_neighbors_none'] = neighbors(columns,p,p,train,y,median,scale)
    for kind,label in zip(MODES,NETS,strict=True):
        guard()
        summary,d = variant(x,train,kind)
        g = np.column_stack((general,summary))
        out[label] = network(kind,g,p,d,lag,train,y,median,scale,seeds,epochs)
        if kind in ('coupled','shifted'):
            # Preserve the local query exactly on rows with no distal evidence.
            query = p.copy()
            active = (d!=0.).any(1)
            query[active] = unit(p[active]+.7*d[active])
            name = 'distal_neighbors' if kind=='coupled' else 'distal_neighbors_shifted'
            out[name] = neighbors(columns,p,query,train,y,median,scale,local=out['distal_neighbors_none'])
        if kind in ('coupled','none'):
            suffix = '' if kind=='coupled' else '_none'
            columns_for_fit = (g,p,d) if kind=='coupled' else (general,p)
            fields = np.concatenate(columns_for_fit,axis=1,dtype=np.float32)
            out['distal_ridge'+suffix],out['distal_boost'+suffix] = conventional(
                fields,train,y,median,scale,trees,guard)
            del fields,columns_for_fit
    if not all(np.isfinite(z).all() for z in out.values()):
        raise ArithmeticError('Nonfinite estimate')
    return {k:out[k] for k in BASE}


def solve(residual,mass):
    """Convex mixture with a positive quadratic term. Check the simplex duality gap."""
    def objective(w):
        error = residual@w
        smooth = np.hypot(error,.05)
        value = mass@smooth+.003*(w@w)
        gradient = residual.T@(mass*error/smooth)+.006*w
        return value,gradient
    k = residual.shape[1]
    result = minimize(objective,np.full(k,1./k),method='SLSQP',jac=True,
                      bounds=[(0.,1.)]*k,constraints=dict(type='eq',fun=lambda w:w.sum()-1.,
                      jac=lambda w:np.ones_like(w)),options=dict(maxiter=300,ftol=1.e-13))
    w = np.maximum(result.x,0.)
    w /= w.sum()
    # Resolve nearly tied boundary solutions by exact one-dimensional transfers.
    for _ in range(500):
        grad = objective(w)[1]
        gap = float(max(0.,w@grad-grad.min()))
        if gap<1.e-6:
            break
        give = np.argmax(np.where(w>0.,grad,-np.inf))
        take = np.argmin(grad)
        direction = np.zeros_like(w)
        direction[take],direction[give] = 1.,-1.
        def slope(amount):
            return objective(w+direction*amount)[1]@direction
        step = w[give] if slope(w[give])<=0. else brentq(slope,0.,w[give])
        w += step*direction
    grad = objective(w)[1]
    gap = float(max(0.,w@grad-grad.min()))
    if not np.isfinite(w).all() or gap>=1.e-5:
        raise ArithmeticError('Inadequate simplex convergence')
    return w,gap


def calibrate(p,y):
    if (p.shape[1:]!=y.shape or not np.isfinite(p).all() or np.isinf(y).any()
            or not np.isfinite(y).any(0).all()):
        raise ValueError('Invalid calibration set')
    valid = np.isfinite(y)
    scale = np.maximum(.025,np.nanmedian(abs(y-np.nanmedian(y,0)),0))
    residual = ((np.moveaxis(p,0,-1)-y[:,:,None])/scale[None,:,None])
    mass = np.broadcast_to(1./valid.sum(0)/y.shape[1],valid.shape)
    pooled,gap = solve(residual[valid],mass[valid])
    weights = []
    for j in range(y.shape[1]):
        rows = residual[valid[:,j],j]
        w,err = solve(rows,np.full(len(rows),1./len(rows)))
        weights.append(.65*w+.35*pooled)
        gap = max(err,gap)
    return np.column_stack(weights),gap


def combine(base,cross,y):
    out,weights,diagnostics = {},{},{}
    for name,components in STACKS.items():
        def packet(values):
            zero = np.zeros_like(values['training_median'])
            return np.stack([zero if k=='zero' else values[k] for k in components])
        w,gap = calibrate(packet(cross),y)
        out[name] = np.einsum('kd,kid->id',w,packet(base))
        weights[name],diagnostics[name] = w.tolist(),gap
    out.update({k:base[k] for k in (*NETS,*CONTROLS)})
    return out,weights,diagnostics
