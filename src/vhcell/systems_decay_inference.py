"""Learn apparent log half-times from aggregate annotations of natural human transcripts."""
from dataclasses import dataclass
import math
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.kernel_approximation import RBFSampler
from xgboost import XGBRegressor
import torch
from torch import nn

NEURAL = ('routes','linear','no_adjust','no_splice','no_codons','no_pairs','no_runs',
          'no_leader','no_cds','no_trailer','core','unrestricted')
CONTROLS = ('median','mean','fixed','ridge','trees','boost','pooled_ridge',
            'pooled_boost','fourier','core_ridge')
SEEDS = (740,1740,2740)
EPOCHS = 32
BATCH = 384
LOG2 = math.log(2.)


@dataclass(frozen=True)
class Design:
    matrix: np.ndarray
    part: np.ndarray
    block: np.ndarray

    def inputs(self,mode):
        # Mask after centering. Preserve all shapes and initial random parameters.
        blank = (self.block!='core' if mode=='core' else self.block==mode.removeprefix('no_'))
        z = self.matrix.copy()
        z[:,blank] = 0.
        return tuple(np.ascontiguousarray(z[:,self.part==k]) for k in range(4))


def standardize(raw,fit):
    """Use only the training chromosomes for scaling, including missingness indicators."""
    ok = np.isfinite(raw)
    center = np.zeros(raw.shape[1])
    available = ok[fit].any(0)
    center[available] = np.nanmedian(raw[fit][:,available],0)
    x = np.where(ok,raw,center)
    x = np.column_stack((x,ok.astype(float)))
    training = x[fit]
    scale = training.std(0)
    z = (x-training.mean(0))/np.where(scale>1.e-7,scale,1.)
    z[:,scale<=1.e-7] = 0.
    return np.clip(z,-5,5).astype(np.float32)


def design(core,context,codons,pairs,fit):
    n = len(fit)
    if (core.shape!=(n,16) or context.shape!=(n,19) or codons.shape!=(n,3,64)
            or pairs.shape!=(n,5,16) or fit.dtype!=bool or not fit.any()):
        raise ValueError('Mismatched reference axes')
    x = core.copy().astype(float)
    cols = list(range(8))+[14]
    x[:,cols] = np.log1p(x[:,cols])
    matrices,parts,blocks = [],[],[]

    def add(data,region,group):
        matrices.append(data)
        parts.extend([region]*data.shape[1])
        blocks.extend([group]*data.shape[1])
    # Partition each core feature once, keeping ORF, leader and trailer separate.
    for j,ids in enumerate(([0,4,5,6,7,8],[2,10,13,14,15],[1,9,12],[3,11])):
        add(x[:,ids],j,'core')
    add(np.log1p(context[:,:11]),0,'splice')
    add(np.log1p(context[:,11:]),3,'runs')
    for section in codons.transpose(1,0,2):
        add(np.log((section+.5)/(section.sum(1,keepdims=True)+32.)),2,'codons')
    for section,region in zip(pairs.transpose(1,0,2),(1,2,3,3,3),strict=True):
        freq = np.log((section+.5)/(section.sum(1,keepdims=True)+8.))
        add(np.column_stack((freq,freq[:,12]-freq[:,3])),region,'pairs')
    raw = np.column_stack(matrices)
    if np.isinf(raw).any():
        raise ValueError('Invalid reference values')
    return Design(standardize(raw,fit),np.array(parts*2),np.array(blocks*2))


def combine(shared,scores,weights,mode):
    """Lifetime is inversely proportional to the sum of positive competing rates."""
    valid = torch.ones(3,dtype=torch.bool,device=scores.device)
    if mode in ('no_leader','no_cds','no_trailer'):
        valid[('no_leader','no_cds','no_trailer').index(mode)] = False
    logw = torch.log_softmax(weights.masked_fill(~valid,-torch.inf),dim=1)
    terms = logw[None]+scores*LOG2
    relative = ((logw.exp()[None]*scores).sum(2) if mode=='linear'
                else torch.logsumexp(terms,dim=2)/LOG2)
    return shared-relative,torch.softmax(terms,dim=2)


class Model(nn.Module):
    def __init__(self,widths,mode):
        super().__init__()
        self.mode = mode
        if mode=='unrestricted':
            self.free = nn.Sequential(nn.Linear(sum(widths),64),nn.SiLU(),nn.Dropout(.15),
                                      nn.Linear(64,24),nn.SiLU(),nn.Linear(24,4))
        else:
            self.heads = nn.ModuleList(nn.Sequential(nn.Linear(width,24),nn.SiLU(),
                nn.Dropout(.15),nn.Linear(24,5)) for width in widths)
            self.weights = nn.Parameter(torch.zeros(4,3))

    def forward(self,parts):
        if self.mode=='unrestricted':
            z = self.free(torch.cat(parts,dim=1))
            return 5.*torch.tanh(z/5.),None
        scores = []
        for x,head in zip(parts,self.heads,strict=True):
            raw = head(x)
            adjust = raw[:,1:]-raw[:,1:].mean(1,keepdim=True)
            z = raw[:,:1]+(0. if self.mode=='no_adjust' else .25)*adjust
            scores.append(3.*torch.tanh(z/3.))
        return combine(scores[0],torch.stack(scores[1:],2),self.weights,self.mode)


def training(mask,y):
    if (mask.dtype!=bool or mask.ndim!=1 or not mask.any() or y.shape!=(len(mask),4)
            or np.isinf(y).any() or np.isfinite(y[mask]).any() or np.isfinite(y).sum(0).min()<2):
        raise ValueError('Insufficient training data or held values present')
    return np.flatnonzero(np.isfinite(y).any(1)),np.nanmedian(y,0)


def regional(x,mask,y,mode,epochs=EPOCHS,seeds=SEEDS,batch=BATCH):
    if mode not in NEURAL:
        raise ValueError('Unknown regional model')
    ids,center = training(mask,y)
    parts = [torch.from_numpy(a) for a in x.inputs(mode)]
    train = [part[ids] for part in parts]
    test = [part[mask] for part in parts]
    target = torch.tensor(np.nan_to_num(y[ids]-center),dtype=torch.float32)
    weight = torch.tensor(np.isfinite(y[ids]),dtype=torch.float32)
    weight = weight/torch.sqrt(weight.sum(0))
    weight = weight*(len(ids)/weight.sum())
    estimates,shares = [],[]
    for seed in seeds:
        torch.manual_seed(seed)
        learner = Model([a.shape[1] for a in parts],mode)
        optimizer = torch.optim.AdamW(learner.parameters(),lr=.002,weight_decay=.03)
        rng = torch.Generator().manual_seed(seed)
        for epoch in range(epochs):
            if epoch==int(.75*epochs):
                optimizer.param_groups[0]['lr'] = .0005
            for index in torch.randperm(len(ids),generator=rng).split(batch):
                pred,_ = learner([p[index] for p in train])
                error = torch.sqrt(.12**2+(pred-target[index]).square())
                loss = (weight[index]*error).sum()/len(index)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(learner.parameters(),2.,error_if_nonfinite=True)
                optimizer.step()
        learner.eval()
        with torch.no_grad():
            pred,share = learner(test)
            estimates.append(pred.numpy()+center)
            if share is not None:
                shares.append(share.numpy())
    return np.mean(estimates,0),np.mean(shares,0) if shares else None


def conventional(x,mask,y,trees=160,fourier=768):
    ids,center = training(mask,y)
    v = x.matrix
    out = {k:np.empty((mask.sum(),4),float) for k in CONTROLS}
    out['fixed'][:] = np.log2(240.)
    out['median'][:] = center
    out['mean'][:] = np.nanmean(y,0)
    core = v[:,x.block=='core']
    basis = RBFSampler(gamma=1./v.shape[1],n_components=fourier,random_state=740)
    transformed = basis.fit(v[ids]).transform(v)
    for k in range(4):
        ok = np.isfinite(y[:,k])
        for method,features,alpha in (('ridge',v,320.),('core_ridge',core,32.),
                                     ('fourier',transformed,.3)):
            est = Ridge(alpha=alpha).fit(features[ok],y[ok,k])
            out[method][:,k] = est.predict(features[mask])
        tree = ExtraTreesRegressor(n_estimators=trees,min_samples_leaf=6,max_features=.18,
                                   random_state=740,n_jobs=1)
        tree.fit(v[ok],y[ok,k])
        out['trees'][:,k] = tree.predict(v[mask])
        boost = XGBRegressor(n_estimators=trees,max_depth=5,learning_rate=.05,n_jobs=1,
            subsample=.8,colsample_bytree=.5,tree_method='hist',min_child_weight=8,
            reg_lambda=4.,random_state=740)
        boost.fit(v[ok],y[ok,k])
        out['boost'][:,k] = boost.predict(v[mask])
    mean = np.nanmean(y[ids]-center,axis=1)
    for name,predictor in [('pooled_ridge',Ridge(alpha=320.)),
        ('pooled_boost',XGBRegressor(n_estimators=trees,max_depth=5,learning_rate=.05,
            n_jobs=1,subsample=.8,colsample_bytree=.5,tree_method='hist',min_child_weight=8,
            reg_lambda=4.,random_state=740))]:
        shared = predictor.fit(v[ids],mean).predict(v[mask])
        out[name][:] = shared[:,None]+center
    return out
