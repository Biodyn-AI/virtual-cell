"""Cross-center calibration of low-growth warnings from complementary plates."""
from copy import deepcopy
import hashlib
from itertools import combinations

import numpy as np
from scipy.special import expit, logit
import torch
from torch import nn
from torch.nn import functional as F

from scripts import repeat_nci_mixture as old

NETS = ('mixture_one','mixture_no_low','warning_binary')
RAW = ('mixture_boost15','mixture_boost9','warning_depth3','warning_depth5')+NETS
CONTROLS = ('warning_mean','warning_logit','warning_simplex','warning_trees','warning_networks','warning_joint')
PENALTY = .001


def event(y):
    return (np.asarray(y,dtype=np.float64)<=-1.).astype(float)


def design(p):
    return np.column_stack([np.ones(len(p)),logit(p.clip(.0001,.9999))])


def logistic(p,y,w,b):
    x = design(p)
    z = x@b
    q = expit(z)
    diff = np.r_[0.,b[1:]-1/p.shape[1]]
    value = w@(np.logaddexp(0.,z)-y*z)+PENALTY*(diff@diff)
    gradient = x.T@(w*(q-y))+2*PENALTY*diff
    hessian = x.T@((w*q*(1.-q))[:,None]*x)
    hessian[1:,1:] += 2*PENALTY*np.eye(len(b)-1)
    return value,gradient,hessian


def calibrate(p,y,w):
    m = p.shape[1]
    b = np.r_[0.,np.full(m,1/m)]
    for _ in range(60):
        value,g,h = logistic(p,y,w,b)
        if np.linalg.eigvalsh(h).min()<=0:
            raise ValueError('Nonpositive curvature')
        if np.max(abs(g))<1.e-9:
            return b
        step = np.linalg.solve(h,g)
        rate = 1.
        while logistic(p,y,w,b-rate*step)[0]>value+1.e-15:
            rate *= .5
            if rate<1.e-10:
                raise RuntimeError('No descent')
        b -= rate*step
    raise RuntimeError('Failed stationarity check')


def simplex(p,y,w):
    # Seven columns permit an exact face-by-face constrained least squares fit.
    m = p.shape[1]
    h = p.T@(p*w[:,None])+PENALTY*np.eye(m)
    rhs = p.T@(w*y)+PENALTY/m
    for size in range(m,0,-1):
        for columns in combinations(range(m),size):
            ids = list(columns)
            block = h[np.ix_(ids,ids)]
            system = np.block([[block,np.ones((size,1))],[np.ones((1,size)),np.zeros((1,1))]])
            v = np.zeros(m)
            v[ids] = np.linalg.solve(system,np.r_[rhs[ids],1.])[:-1]
            if v.min()<0.:
                continue
            g = 2*(h@v-rhs)
            if abs(v.sum()-1.)<1.e-12 and g@v-g.min()<1.e-10:
                return v
    raise RuntimeError('No certified simplex weights')


def fit(p,y,w):
    if (p.shape!=(len(y),7) or w.shape!=y.shape or w.min()<=0 or not np.isclose(w.sum(),1.)
            or not 0<=p.min()<=p.max()<=1 or not np.array_equal(np.unique(y),[0.,1.])):
        raise ValueError('Require all seven probabilities, binary labels and balanced weights')
    pair = min(combinations(range(7),2),key=lambda ids:w@((p[:,ids].mean(1)-y)**2))
    return dict(pair=pair,simplex=simplex(p,y,w),trees=calibrate(p[:,:4],y,w),
                networks=calibrate(p[:,4:],y,w),joint=calibrate(p,y,w))


def apply(p,fitted):
    return np.column_stack([p.mean(1),expit(design(p)[:,1:].mean(1)),p@fitted['simplex'],
                            expit(design(p[:,:4])@fitted['trees']),
                            expit(design(p[:,4:])@fitted['networks']),expit(design(p)@fitted['joint'])])


def train(x,y,weights,seed,*,steps=2400,tail=800,every=20,progress=None):
    if (x.shape!=(len(y),88) or weights.shape!=y.shape or weights.min()<=0 or
            not np.isclose(weights.sum(),1.) or not np.isfinite(y).all() or not np.isfinite(x).all()
            or not every<=tail<=steps or steps%every or tail%every):
        raise ValueError('Invalid weighted training packet or averaging schedule')
    torch.manual_seed(seed)
    template = old.model()
    arms = {}
    for key in NETS:
        net = deepcopy(template)
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
        arms[key] = (net,opt,scheduler,torch.optim.swa_utils.AveragedModel(net))
    rng = np.random.default_rng(seed)
    a,b = (torch.as_tensor(v,dtype=torch.float32) for v in (x,y))
    labels = torch.as_tensor(event(y),dtype=torch.float32)
    trace = []
    for step in range(1,steps+1):
        ids = rng.choice(len(y),512,p=weights)
        features,target = a[ids],b[ids]
        losses = []
        for key,(net,opt,schedule,average) in arms.items():
            opt.zero_grad(set_to_none=True)
            output = net(features)
            if key=='warning_binary':
                loss = F.binary_cross_entropy_with_logits(output[:,3],labels[ids])
            else:
                loss = old.objective(output,target,key)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            if step>steps-tail and step%every==0:
                average.update_parameters(net)
            losses.append(loss.item())
        trace.append([hashlib.sha256(ids.tobytes()).hexdigest(),*losses])
        if progress and step%200==0:
            progress(step)
    return {k:v[-1].module.state_dict() for k,v in arms.items()},trace
