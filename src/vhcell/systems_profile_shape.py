"""Study 784. Nonlinear expression profiles and a training-only kernel approximation."""
import numpy as np
from scipy.linalg import solve_triangular
import torch
from torch import nn

from vhcell import systems_cis_dynamics as cis
from vhcell import systems_response_basis as old


SEEDS = (784,1784,2784,3784,4784)
EARLIER = old.stacks()['stack_no_regions']
NEW = ('shape_net','shape_linear','shape_shuffled','shape_kernel')
BASE = NEW+EARLIER


def stacks():
    return dict(shape=('shape_net','shape_kernel',*EARLIER),
                shape_no_kernel=('shape_net',*EARLIER),
                shape_no_net=('shape_kernel',*EARLIER),
                shape_no_hinges=('shape_linear','shape_kernel',*EARLIER),
                shape_permuted=('shape_shuffled','shape_kernel',*EARLIER))


NAMES = (*stacks(),*NEW)


def kernel(x,y,train,landmarks=768,penalty=.75):
    """Approximate (1 + squared distance/2)^−1 by projection onto sampled training rows."""
    if landmarks<1 or penalty<=0. or not train.any() or not np.isnan(y[~train]).all():
        raise ValueError('Invalid landmarks, penalty or training boundary')
    ids = np.random.default_rng(784).choice(np.flatnonzero(train),min(landmarks,train.sum()),replace=False)
    norms = (x*x).sum(1)
    gram = x@x[ids].T
    gram *= -1.
    gram += .5*(norms[:,None]+norms[ids])
    np.maximum(gram,0.,out=gram)
    gram += 1.
    np.reciprocal(gram,out=gram)
    # Numerical jitter also handles genes with indistinguishable profiles.
    chol = np.linalg.cholesky(gram[ids]+1.e-10*np.eye(len(ids)))
    z = solve_triangular(chol,gram.T,lower=True,check_finite=False).T
    del gram
    center = np.nanmedian(y[train],0)
    scale = np.maximum(.025,np.nanmedian(abs(y[train]-center),0))
    residual = np.nan_to_num((y[train]-center)/scale).clip(-4,4)
    a = z[train]
    weights = np.linalg.solve(a.T@a+penalty*np.eye(len(ids)),a.T@residual)
    return center+scale*(z[~train]@weights)


def hinges(x,nonlinear):
    high,low = torch.relu(x-1.),torch.relu(-x-1.)
    if not nonlinear:
        high,low = torch.zeros_like(high),torch.zeros_like(low)
    return torch.cat((x,high,low),1)


class ProfileResponse(nn.Module):
    def __init__(self,widths,clocks):
        super().__init__()
        self.context = nn.Linear(widths[0],48)
        self.binding = nn.Sequential(nn.Dropout(.25),nn.Linear(widths[1],48))
        self.expression = nn.Sequential(nn.Dropout(.10),nn.Linear(widths[2],48))
        self.response = nn.Sequential(nn.Linear(144,80),nn.SiLU(),nn.Dropout(.15),
                                      nn.Linear(80,48),nn.SiLU(),nn.Linear(48,clocks))

    def forward(self,context,binding,expression):
        a = self.context(context)
        b = self.expression(expression)+.25*self.binding(binding)
        return self.response(torch.cat((a,b,a*torch.tanh(b)),1))


def network(blocks,train,y,seeds,epochs):
    target = y[train]
    median = np.nanmedian(target,0)
    scale = np.maximum(.025,np.nanmedian(abs(target-median),0))
    labels = torch.tensor(np.nan_to_num((target-median)/scale),dtype=torch.float32)
    present = np.isfinite(target)
    weight = torch.tensor(present*len(target)/present.sum(0),dtype=torch.float32)
    fit = torch.as_tensor(np.flatnonzero(train))
    hold = torch.as_tensor(np.flatnonzero(~train))
    estimates = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = ProfileResponse([a.shape[1] for a in blocks],y.shape[1])
        opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.05)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0003)
        for _ in range(epochs):
            model.train()
            for batch in torch.randperm(len(fit)).split(512):
                idx = fit[batch]
                err = model(*(a[idx] for a in blocks))-labels[batch]
                loss = (torch.sqrt(err.square()+.08**2)*weight[batch]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
            scheduler.step()
        model.eval()
        with torch.no_grad():
            estimates.append(median+scale*model(*(a[hold] for a in blocks)).numpy())
    return np.mean(estimates,0)


def fit(inputs,profiles,y,train,seeds=SEEDS,epochs=15,guard=lambda:None):
    if (train.dtype!=bool or train.shape!=(len(y),) or train.all() or y.ndim!=2
            or not np.isnan(y[~train]).all() or np.isinf(y).any()
            or np.any(np.isfinite(y[train]).sum(0)<2)):
        raise ValueError('Leaking chromosome or missing clock')
    stats,relative = [np.column_stack(parts) for parts in zip(*map(old.profile,profiles),strict=True)]
    context = cis.standard(np.column_stack((inputs.general,stats)),train)
    binding = cis.standard(inputs.unfiltered,train)
    measured = old.context_features(relative,train)
    raw,mask = (torch.tensor(a,dtype=torch.float32) for a in np.hsplit(measured,2))
    x,f = (torch.tensor(a,dtype=torch.float32) for a in (context,binding))
    out = {}
    for mode in NEW[:3]:
        guard()
        expression = torch.cat((hinges(raw,mode!='shape_linear'),mask),1)
        if mode=='shape_shuffled':
            expression = expression[old.permutation(stats,train)]
        out[mode] = network((x,f,expression),train,y,seeds,epochs)
    guard()
    # Limit the contribution of the much wider expression block to the distance.
    design = np.column_stack([z*np.sqrt(w/z.shape[1]) for z,w in
                              ((context,.35),(binding,.10),(measured,.55))])
    out['shape_kernel'] = kernel(design,y,train)
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError('Nonfinite profile estimate')
    return out


def combine(base,cross,y):
    """Weights come exclusively from inner predictions for the training genes."""
    weights,estimates,diagnostics = {},{},{}
    for name,members in stacks().items():
        diagnostics[name] = {}
        w = cis.calibrate(np.stack([cross[k] for k in members]),y,diagnostics[name])
        estimates[name] = sum(v*base[k] for v,k in zip(w,members,strict=True))
        weights[name] = w.tolist()
    estimates.update({k:base[k] for k in NEW})
    return estimates,weights,diagnostics
