"""Chromosome-held inference of RNA dynamics from accessible binding profiles."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
from xgboost import XGBRegressor

VARIANTS = ('coupled','degree','permute','upstream','unfiltered','uncorrected',
            'no_dynamic','no_residual','uniform','instant')
CONVENTIONAL = ('median','zero','ridge','boost','flat')
BASE = VARIANTS + CONVENTIONAL + ('mean','general_ridge','general_boost','general_flat')
SEEDS = (747,1747)
EPOCHS = 15
TREES = 100


def stacks():
    candidates = {'cis':('coupled',*CONVENTIONAL), 'conventional':CONVENTIONAL,
                  'general':('degree','median','zero','general_ridge','general_boost','general_flat')}
    for name in VARIANTS[1:]:
        candidates['stack_'+name] = (name,*CONVENTIONAL)
    return candidates


NAMES = (*stacks(),*BASE)


@dataclass(frozen=True)
class Inputs:
    general: np.ndarray
    paired: np.ndarray
    upstream: np.ndarray
    unfiltered: np.ndarray
    processing: np.ndarray
    half: np.ndarray
    series: np.ndarray
    minutes: np.ndarray


def masked(y,fold,excluded):
    if (len(excluded) not in (1,2) or len(set(excluded))!=len(excluded)
            or not set(excluded)<=set(fold)):
        raise ValueError('Invalid split')
    v = y.copy()
    v[np.isin(fold,excluded)] = np.nan
    return v


def step(t,a,b):
    """Unit input at t=0 through two first-order pools, including equal rates."""
    d = abs(a-b)
    r = np.minimum(a,b)
    gap = np.divide(-np.expm1(-d*t),d,out=np.full_like(d,t,dtype=float),where=d>0)
    return 1.-np.exp(-r*t)*(1.+r*gap)


def transport(processing,half,series,minutes):
    """K[i,t,k] maps the production change during interval k into mature RNA at t."""
    if (not np.isfinite(processing).all() or not np.isfinite(half).all()
            or np.any(processing<=0) or np.any(half<=0)
            or processing.shape!=half.shape or series.shape!=minutes.shape):
        raise ValueError('Invalid lifetimes or clock')
    n,d = len(half),len(minutes)
    kernel = np.zeros((n,d,d))
    a,b = 1./processing,math.log(2.)/half
    for name in np.unique(series):
        ids = np.flatnonzero(series==name)
        times = np.r_[0.,minutes[ids]]
        if not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise ValueError('Invalid clock')
        for k,t in enumerate(ids):
            right = np.zeros(n)
            for j in range(k,-1,-1):
                left = step(times[k+1]-times[j],a,b)
                kernel[:,t,ids[j]] = left-right
                right = left
    if kernel.min() < -1.e-12 or kernel.sum(-1).max()>1.+1.e-12:
        raise ArithmeticError('Unphysical integration weights')
    return np.maximum(kernel,0.)


def standard(x,train):
    """Impute with training means. Zero-variance columns carry no signal."""
    v = np.asarray(x,float)
    ok = np.isfinite(v)
    counted = np.maximum(1,ok[train].sum(0))
    mean = np.where(ok[train],v[train],0.).sum(0)/counted
    z = np.where(ok,v-mean,0.)
    sd = np.sqrt((z[train]**2).sum(0)/counted)
    return np.divide(z,sd,where=sd>1.e-6,out=np.zeros_like(z)).clip(-5.,5.)


def residualize(f,x,train,penalty=.08):
    """Remove binding expected from general promoter features and link density."""
    design = np.column_stack((np.ones(len(x)),x))
    v = design[train]
    reg = np.eye(v.shape[1])*train.sum()*penalty
    reg[0,0] = 0.
    beta = np.linalg.solve(v.T@v+reg,v.T@f[train])
    return f-design@beta


def shuffle_order(f,train,seed):
    """Labels never enter the permutation. Preserve each side of the split."""
    rng = np.random.default_rng(seed)
    result = np.arange(len(f))
    bucket = np.floor(np.log2(1.+f.sum(1))*2).astype(int)
    for mask in train,~train:
        for value in np.unique(bucket[mask]):
            ids = np.flatnonzero(mask&(bucket==value))
            result[ids] = rng.permutation(ids)
    return result


def calibrate(p,y,diagnostic=None):
    """Fit convex weights by clock with a quadratic penalty for clock-specific drift."""
    k,n,d = p.shape
    valid = np.isfinite(y)
    if y.shape!=(n,d) or not valid.any(0).all() or not np.isfinite(p).all():
        raise ValueError('Invalid inner estimates or observations')
    scale = np.maximum(.025,np.nanmedian(abs(y-np.nanmedian(y,0)),0))
    diff = np.where(valid[None],(p-y)/scale,0.)
    mass = valid.sum(0)
    def objective(params):
        w = params.reshape(k,d)
        error = np.einsum('kd,knd->nd',w,diff)
        rho = np.sqrt(error**2+.03**2)
        shift = w-w.mean(1,keepdims=True)
        loss = np.sum(rho/mass)+.003*np.sum(shift**2)+.0001*np.sum(w**2)
        delta = np.einsum('nd,knd->kd',error/rho/mass,diff)+.006*shift+.0002*w
        return loss,delta.ravel()
    constraint = np.tile(np.eye(d),(1,k))
    fit = minimize(objective,np.full(k*d,1./k),method='SLSQP',jac=True,
                   constraints=dict(type='eq',fun=lambda p:constraint@p-1.,
                                    jac=lambda p:constraint),
                   bounds=[(0.,1.)]*(k*d),options=dict(ftol=1.e-12,maxiter=300))
    if not np.isfinite(fit.fun) or not np.isfinite(fit.x).all():
        raise ArithmeticError('Invalid calibration')
    w = np.maximum(0.,fit.x.reshape(k,d))
    w /= w.sum(0)
    # Convex objective. The directional gap bounds possible improvement by clock.
    gradient = objective(w.ravel())[1].reshape(k,d)
    gap = np.maximum(0.,(w*gradient).sum(0)-gradient.min(0))
    if diagnostic is not None:
        diagnostic.update(success=bool(fit.success),status=int(fit.status),iterations=int(fit.nit),
                          max_gap=float(gap.max()),total_gap=float(gap.sum()),objective=float(fit.fun))
    if not np.isfinite(gap).all() or gap.max()>1.e-5:
        raise ArithmeticError('Inadequate calibration convergence')
    return w


def combine(base,cross,y,diagnostics=None):
    weights,estimates = {},{}
    for name,group in stacks().items():
        note = {}
        w = calibrate(np.stack([cross[k] for k in group]),y,note)
        if diagnostics is not None:
            diagnostics[name] = note
        estimates[name] = sum(v*base[k] for v,k in zip(w,group,strict=True))
        weights[name] = w.tolist()
    estimates.update({k:base[k] for k in BASE})
    return estimates,weights


class Response(nn.Module):
    """Residual factor activities and combinations can affect production and the readout."""
    def __init__(self,width,factors,clocks,kind):
        super().__init__()
        self.kind = kind
        if kind=='flat':
            self.unrestricted = nn.Sequential(nn.Linear(width+factors,80),nn.SiLU(),
                nn.Dropout(.2),nn.Linear(80,48),nn.SiLU(),nn.Linear(48,clocks))
            return
        self.general = nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Dropout(.12))
        self.mix = nn.Sequential(nn.Linear(factors,48,bias=False),nn.SiLU(),nn.Dropout(.25))
        self.interaction = nn.Sequential(nn.Linear(96,48),nn.SiLU(),nn.Dropout(.15))
        self.linear = nn.Linear(factors,clocks,bias=False)
        self.production = nn.Linear(48,clocks)
        self.readout = nn.Linear(48,clocks)

    def forward(self,x,f,kernel,scale):
        if self.kind=='flat':
            return scale*self.unrestricted(torch.cat((x,f),1))
        features = self.interaction(torch.cat((self.general(x),self.mix(f)),1))
        log_drive = 3.*torch.tanh(self.production(features)+.25*self.linear(f))
        if self.kind=='instant':
            dynamic = log_drive
        else:
            change = torch.bmm(kernel,torch.expm1(math.log(2.)*log_drive).unsqueeze(-1))
            dynamic = torch.log1p(change.squeeze(-1))/math.log(2.)
        direct = scale*self.readout(features)
        if self.kind=='no_residual':
            return dynamic
        if self.kind=='no_dynamic':
            return direct
        return direct+dynamic


def network(kind,x,f,kernel,train,y,seeds,epochs):
    target = y[train]
    median = np.nanmedian(target,0)
    scale = np.maximum(.025,np.nanmedian(abs(target-median),0))
    scale_t = torch.tensor(scale,dtype=torch.float32)
    present = np.isfinite(target)
    weight = torch.tensor(present*len(target)/present.sum(0),dtype=torch.float32)
    residual = torch.tensor(np.nan_to_num(target-median),dtype=torch.float32)
    tx,tf,tk = [torch.as_tensor(z,dtype=torch.float32) for z in (x,f,kernel)]
    fit = torch.as_tensor(np.flatnonzero(train))
    hold = torch.as_tensor(np.flatnonzero(~train))
    estimates = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = Response(x.shape[1],f.shape[1],y.shape[1],kind)
        opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.04)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0004)
        for _ in range(epochs):
            model.train()
            for batch in torch.randperm(len(fit)).split(512):
                idx = fit[batch]
                prediction = model(tx[idx],tf[idx],tk[idx],scale_t)
                error = (prediction-residual[batch])/scale_t
                loss = (torch.sqrt(error.square()+.08**2)*weight[batch]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
            scheduler.step()
        model.eval()
        with torch.no_grad():
            estimates.append(model(tx[hold],tf[hold],tk[hold],scale_t).numpy()+median)
    return np.mean(estimates,0)


def conventional(x,y,train,trees,guard):
    """Equal-input controls with clock-wise fits. Median loss for boosted trees."""
    pred = np.zeros((2,int((~train).sum()),y.shape[1]))
    for j in range(y.shape[1]):
        observed = train&np.isfinite(y[:,j])
        u,v = x[observed],y[observed,j]
        center = np.median(v)
        cap = max(.1,4.*np.median(abs(v-center)))
        reg = np.eye(u.shape[1])*.35*len(u)
        coef = np.linalg.solve(u.T@u+reg,u.T@(v-center).clip(-cap,cap))
        pred[0,:,j] = center+x[~train]@coef
        guard()
        model = XGBRegressor(objective='reg:absoluteerror',n_estimators=trees,
            tree_method='hist',max_depth=5,learning_rate=.06,subsample=.85,
            colsample_bytree=.55,min_child_weight=40,max_bin=64,n_jobs=1,random_state=747+j)
        pred[1,:,j] = model.fit(u,v).predict(x[~train])
    return pred


def fit(inputs,y,train,seeds=SEEDS,epochs=EPOCHS,trees=TREES,guard=lambda:None):
    """No holdout observation or availability mask may reach this estimator."""
    if (train.dtype!=bool or train.shape!=(len(y),) or train.all() or
            np.any(np.isfinite(y[~train])) or np.isinf(y).any()
            or np.any(np.isfinite(y[train]).sum(0)<2)):
        raise ValueError('Leaking chromosome or missing clock')
    x = standard(inputs.general,train)
    f = inputs.paired
    raw = standard(f,train)
    kernel = transport(inputs.processing,inputs.half,inputs.series,inputs.minutes)
    uniform = transport(np.full(len(y),10.),np.full(len(y),240.),inputs.series,inputs.minutes)
    if kernel.shape[1]!=y.shape[1]:
        raise ValueError('Changed clock roster')
    order = shuffle_order(f,train,747)
    def adjust(values):
        return standard(residualize(values,x,train),train)
    correct = adjust(f)
    special = dict(degree=np.zeros_like(f),permute=adjust(f[order]),
                   upstream=adjust(inputs.upstream),unfiltered=adjust(inputs.unfiltered),
                   uncorrected=raw)
    out = {}
    for kind in VARIANTS:
        guard()
        out[kind] = network(kind,x,special.get(kind,correct),uniform if kind=='uniform' else kernel,
                            train,y,seeds,epochs)
    out['median'] = np.tile(np.nanmedian(y[train],0),((~train).sum(),1))
    out['zero'] = np.zeros_like(out['median'])
    out['mean'] = np.tile(np.nanmean(y[train],0),((~train).sum(),1))
    for prefix,z in [('',raw),('general_',np.empty((len(x),0)))]:
        guard()
        out[prefix+'flat'] = network('flat',x,z,kernel,train,y,seeds,epochs)
        out[prefix+'ridge'],out[prefix+'boost'] = conventional(np.column_stack((x,z)),y,train,trees,guard)
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError('Nonfinite response')
    return {name:out[name] for name in BASE}
