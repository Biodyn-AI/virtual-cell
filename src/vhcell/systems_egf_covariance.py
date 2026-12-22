"""Conditional rank responses from gene covariance and multi-quantile regression."""
import numpy as np
from scipy.linalg import cholesky,cho_solve,solve_triangular
import torch
from torch import nn
from xgboost import XGBRegressor

from vhcell import systems_egf_rank as rank
from vhcell.systems_response_basis import profile
from vhcell.systems_cis_dynamics import standard

KERNELS = ('linear','interaction')
BASE = tuple(k+'_'+target for k in KERNELS for target in ('raw','robust','adapted'))
STACKS = ('posterior','original','linear_pool','quantiles','center','boost','own')
NAMES = STACKS+BASE


def reference(views,train,column):
    """Treat each gene as a profile. No across-gene transformation uses the test group."""
    if len(views)!=3 or train.dtype!=bool or train.all() or not train.any():
        raise ValueError('Expected line, cell and tissue views')
    blocks,statistics = [],[]
    for values in views:
        summary,relative = profile(values)
        statistics.append(summary)
        # Shrink correlations for nearly constant or partially observed genes.
        x = np.nan_to_num(relative,nan=0.)
        x /= np.sqrt((x*x).sum(1,keepdims=True)+.08*x.shape[1])
        blocks.append(x.astype(np.float32))
    position = rank.positions(views[0][:,column],train)
    stats = np.column_stack((*statistics,position,position*(1-position)))
    context = standard(stats,train).clip(-3,3)
    biological = np.column_stack((context,np.ones(len(train))))
    biological /= np.sqrt((biological**2).sum(1,keepdims=True))
    blocks.append(biological.astype(np.float32))
    return blocks,context


def kernel(blocks,mode,a,b):
    if mode not in KERNELS:
        raise ValueError('Unknown covariance')
    weights = (.66,.20,.14)
    x = sum(w*(v[a]@v[b].T) for w,v in zip(weights,blocks[:3],strict=True))
    state = blocks[3][a]@blocks[3][b].T
    if mode=='linear':
        return .85*x+.15*state
    # Similar response profiles matter more under similar baseline expression.
    # All coefficients are nonnegative in this sum of product kernels.
    return .08*state+.32*x+.28*(state*x)+.22*(x*x)+.10*np.exp(2.*(x-1.))


def factor(blocks,mode,anchors,ridge=.025):
    """Nyström features from a regularized training-only landmark kernel."""
    gram = kernel(blocks,mode,anchors,anchors)
    gram.flat[::len(gram)+1] += ridge
    root = cholesky(gram,lower=True,check_finite=True)
    rows = len(blocks[0])
    features = np.empty((rows,len(anchors)),dtype=gram.dtype)
    for start in range(0,rows,1024):
        ids = np.arange(start,min(start+1024,rows))
        k = kernel(blocks,mode,ids,anchors)
        features[ids] = solve_triangular(root,k.T,lower=True,check_finite=False).T
    return features


def ridge(z,ids,y,penalty,weights=None):
    """Fit multiple transformed targets with the same design and noise model."""
    x = z[ids]
    a = x if weights is None else x*weights[:,None].astype(x.dtype)
    gram = x.T@a
    gram.flat[::len(gram)+1] += penalty
    root = cholesky(gram,lower=True,overwrite_a=True,check_finite=True)
    beta = cho_solve((root,True),a.T@y.astype(x.dtype),check_finite=True)
    return z@beta


def estimate(blocks,train,y,count=2048,checkpoint=lambda:None):
    if (train.dtype!=bool or y.ndim!=2 or len(train)!=len(y) or not np.isnan(y[~train]).all()
            or np.isinf(y).any() or np.any(abs(y)>1) or np.any(np.isfinite(y).sum(0)<3)):
        raise ValueError('Invalid response packet')
    anchors = np.random.default_rng(867).permutation(np.flatnonzero(train))[:count]
    out = np.empty((len(BASE),(~train).sum(),y.shape[1]))
    for k,mode in enumerate(KERNELS):
        checkpoint()
        z = factor(blocks,mode,anchors)
        for j in range(y.shape[1]):
            ids = np.flatnonzero(np.isfinite(y[:,j]))
            observed = y[ids,j]
            center = np.median(observed)
            width = max(.0001,np.median(abs(observed-center)))
            unit = (observed-center)/width
            targets = np.column_stack((unit.clip(-8.,8.),np.arcsinh(unit/1.5)))
            observed_fit = ridge(z,ids,targets,.8)
            # One robust update. The residual is computed only on fitted observations.
            residual = unit-observed_fit[ids,0]
            weights = 1./np.sqrt(1.+(residual/1.35)**2)
            adapted = ridge(z,ids,targets[:,:1],.25,weights)
            values = np.column_stack((observed_fit[:,0],1.5*np.sinh(observed_fit[:,1].clip(-4,4)),adapted))
            out[3*k:3*k+3,:,j] = center+width*values[~train].T
        del z
    return out.clip(-1.,1.)


def design(p,bio,train,j,mode):
    if mode=='original':
        p = p[:,:9]
    cols = [j] if mode=='own' else [j]+[k for k in range(p.shape[2]) if k!=j]
    local = p[:,:,cols].transpose(0,2,1)
    scale = np.maximum(1.e-6,np.median(abs(local[train]),axis=0))
    z = np.arcsinh(.5*local/scale)
    summary = np.column_stack((z.mean(2),z.std(2),np.abs(z).mean(2)))
    return np.column_stack((z.reshape(len(p),-1),summary,standard(bio,train))).clip(-6,6)


def quantile_loss(logits,target,distribution):
    median = logits[:,0]
    centered = target-median
    loss = torch.sqrt(centered.square()+.04**2).mean()
    if not distribution:
        return loss
    # Predict ordered conditional quantiles as distances from the median.
    gap = nn.functional.softplus(logits[:,1:])
    offsets = torch.stack((-gap[:,0]-gap[:,1],-gap[:,0],gap[:,2],gap[:,2]+gap[:,3]),1)
    diff = centered[:,None]-offsets
    q = diff.new_tensor([.1,.25,.75,.9])
    return loss+.6*torch.maximum(q*diff,(q-1)*diff).mean()


def learn(x,train,y,seeds,epochs,distribution):
    predictors = torch.as_tensor(x,dtype=torch.float32)
    fit,hold = predictors[train],predictors[~train]
    truth = torch.as_tensor(y,dtype=torch.float32)
    estimates = []
    for seed in seeds:
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Dropout(.15),
                                nn.Linear(64,32),nn.SiLU(),nn.Linear(32,5 if distribution else 1))
        opt = torch.optim.AdamW(network.parameters(),lr=.004,weight_decay=.04)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0004)
        for _ in range(epochs):
            for batch in torch.randperm(len(fit)).split(384):
                loss = quantile_loss(network(fit[batch]),truth[batch],distribution)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            scheduler.step()
        network.eval()
        with torch.no_grad():
            estimates.append(network(hold)[:,0].numpy())
    return np.mean(estimates,0)


def combine(p,bio,train,y,j,seeds=(867,1867,2867,3867,4867),epochs=16):
    if (p.ndim!=3 or p.shape[1]!=9+len(BASE) or len(bio)!=len(p) or train.dtype!=bool
            or train.shape!=(len(p),) or y.shape!=(train.sum(),) or not np.isfinite(y).all()
            or not np.isfinite(p).all() or (abs(y)>1).any()):
        raise ValueError('Invalid calibration')
    center = np.median(y)
    scale = max(.0001,np.median(abs(y-center)))
    def stack(bank,x):
        wide = bank[:,:,j].T[:,:,None]
        signed,_ = rank.programs.pool(wide[:,train],wide[:,~train],y[:,None])
        neural = [center+scale*learn(x,train,(y-center)/scale,seeds,epochs,mode)
                  for mode in (True,False)]
        pred = .30*signed[:,0]+.35*neural[0]+.35*neural[1]
        return pred,signed[:,0],*neural
    x = design(p,bio,train,j,'joint')
    full,linear,quantiles,median = stack(p,x)
    original = stack(p[:,:9],design(p,bio,train,j,'original'))[0]
    own = stack(p,design(p,bio,train,j,'own'))[0]
    tree = XGBRegressor(objective='reg:absoluteerror',n_estimators=140,max_depth=4,
                        learning_rate=.055,subsample=.85,colsample_bytree=.7,min_child_weight=40,
                        tree_method='hist',max_bin=64,n_jobs=1,random_state=867)
    boost = tree.fit(x[train],y).predict(x[~train])
    return np.stack((full,original,linear,quantiles,median,boost,own)).clip(-1.,1.)
