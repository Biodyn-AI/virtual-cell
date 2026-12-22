"""Conditional median and lower-tail warnings on historical percent-growth measurements."""
from copy import deepcopy
import hashlib

import numpy as np
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ('mixture_no_low','mixture_one','mixture_likelihood','mixture_cumulative',
        'mixture_absolute','mixture')
GROWTH = ARMS[:-1]+('mixture_mean','mixture_medians','mixture')
ALERTS = ('mixture_constant','mixture_logistic','mixture_trees','mixture_boost15','mixture_boost9')+ARMS[:4]+('mixture',)
TICKS = (-2.,-1.,-.5,0.,.5,1.,2.)


def scale(x,q):
    """Reuse the development center and spread unchanged on receiving plates."""
    a,mid,b = np.quantile(x,[.25,.5,.75],axis=0)
    width = np.maximum(1.,b-a)
    return np.arcsinh((x-mid)/width),np.arcsinh((q-mid)/width)


def model():
    net = nn.Sequential(nn.Linear(88,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),
                        nn.Linear(64,48),nn.SiLU(),nn.Linear(48,9))
    with torch.no_grad():
        net[-1].weight.mul_(.1)
        net[-1].bias.copy_(torch.tensor([-1.,1.,-1.,0.,.5,.5,-.2,-1.2,-.2]))
    return net


def unpack(raw,arm):
    if arm not in ARMS or arm=='mixture_absolute':
        raise ValueError('Require a probability-capable model')
    sl = slice(1,2) if arm=='mixture_one' else slice(1,3) if arm=='mixture_no_low' else slice(3)
    mid = raw[...,3:4]
    positive = .05+F.softplus(raw[...,4:])
    centers = torch.cat((mid-positive[...,:1],mid,mid+positive[...,1:2]),dim=-1)
    return raw[...,:3][...,sl],centers[...,sl],positive[...,2:][...,sl]


def parameters(raw,arm):
    logits,mu,sd = unpack(raw,arm)
    return logits.softmax(-1),mu,sd


def objective(raw,y,arm):
    if arm=='mixture_absolute':
        return (y-raw[:,3]).abs().mean()
    logits,mu,sd = unpack(raw,arm)
    z = (y[:,None]-mu)/sd
    # The two log-sigmoids avoid underflow for observations far from a component.
    log_density = F.logsigmoid(z)+F.logsigmoid(-z)-sd.log()
    nll = -torch.logsumexp(logits.log_softmax(1)+log_density,dim=1).mean()
    if arm=='mixture_likelihood':
        return nll
    ticks = raw.new_tensor(TICKS)
    cdf = (((ticks-mu[:,:,None])/sd[:,:,None]).sigmoid()*logits.softmax(1)[:,:,None]).sum(1)
    error = (cdf-(y[:,None]<=ticks).to(raw.dtype)).square().sum(1).mean()
    return error if arm=='mixture_cumulative' else nll+error


def train(x,y,weights,seed,*,steps=2400,tail=800,every=20,progress=None):
    if (x.shape!=(len(y),88) or weights.shape!=y.shape or weights.min()<=0 or
            not np.isclose(weights.sum(),1.) or not np.isfinite(y).all() or not np.isfinite(x).all()
            or not every<=tail<=steps or steps%every or tail%every):
        raise ValueError('Invalid weighted training packet or averaging schedule')
    torch.manual_seed(seed)
    template = model()
    arms = {}
    for key in ARMS:
        net = deepcopy(template)
        opt = torch.optim.AdamW(net.parameters(),lr=.001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
        arms[key] = (net,opt,scheduler,torch.optim.swa_utils.AveragedModel(net))
    rng = np.random.default_rng(seed)
    a,b = (torch.as_tensor(v,dtype=torch.float32) for v in (x,y))
    trace = []
    for step in range(1,steps+1):
        ids = rng.choice(len(y),512,p=weights)
        features,target = a[ids],b[ids]
        losses = []
        for key,(net,opt,schedule,average) in arms.items():
            opt.zero_grad(set_to_none=True)
            loss = objective(net(features),target,key)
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


def median(w,mu,sd):
    """The median of a positive-weight logistic mixture lies between the extreme locations."""
    lo,hi = mu.min(-1),mu.max(-1)
    for _ in range(60):
        mid = (lo+hi)*.5
        below = (w*expit((mid[...,None]-mu)/sd)).sum(-1)<.5
        lo,hi = np.where(below,mid,lo),np.where(below,hi,mid)
    return .5*(lo+hi)


def combine(raw,start,arm):
    """Issue an equal mixture across seeds, plus the designated point controls."""
    if raw.shape!=(4,len(start),9) or not np.isfinite(raw).all():
        raise ValueError('Require four complete network outputs per receiving row')
    if arm=='mixture_absolute':
        return {arm:start+10.*raw[:,:,3].mean(0)}
    members = [v.numpy() for v in parameters(torch.as_tensor(raw,dtype=torch.float64),arm)]
    w,mu,sd = [v.transpose(1,0,2).reshape(len(start),-1) for v in members]
    w = w/4.
    point = median(w,mu,sd)
    prob = (w*expit((-1.-mu)/sd)).sum(1)
    estimates = {arm:start+10.*point,'probability':prob}
    if arm=='mixture':
        estimates['mixture_mean'] = start+10.*(w*mu).sum(1)
        estimates['mixture_medians'] = start+10.*median(*members).mean(0)
    return estimates


def direct_classifiers(x,y,w,q,*,trees=256,iterations=(100,160)):
    labels = y<=-1.
    estimators = [LogisticRegression(C=1.,max_iter=2000),
                  ExtraTreesClassifier(n_estimators=trees,min_samples_leaf=40,max_features=1.,
                                       n_jobs=1,random_state=432)]
    estimators.extend(HistGradientBoostingClassifier(loss='log_loss',learning_rate=.05,
                      max_iter=n,max_leaf_nodes=leaves,min_samples_leaf=100,
                      early_stopping=False,random_state=432)
                      for n,leaves in zip(iterations,(15,9),strict=True))
    forecasts = {ALERTS[0]:np.full(len(q),w@labels)}
    for name,estimator in zip(ALERTS[1:5],estimators,strict=True):
        estimator.fit(x,labels,sample_weight=w*len(x))
        forecasts[name] = estimator.predict_proba(q)[:,1]
    return forecasts
