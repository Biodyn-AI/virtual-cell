"""Study 765. Conditional estimates for previously measured human RNA experiments."""
import numpy as np
from sklearn.linear_model import Ridge
import torch
from torch import nn
from torch.nn import functional as F
from xgboost import XGBRegressor

from vhcell.systems_decay_inference import design, standardize
from vhcell.systems_polysomes_context import _smooth_terms


SEEDS = (765, 1765, 2765)
EPOCHS = 16
MODES = ('full', 'core', 'permuted', 'no_aux')
COMPONENTS = ('mixed', 'location', 'direct')


def median(location, scale, mass):
    """The central quantile of a logistic distribution with an extra atom at zero."""
    if (location.shape != scale.shape or scale.shape != mass.shape
            or not np.isfinite([location, scale, mass]).all() or np.any(scale <= 0.)
            or not ((mass >= 0.) & (mass <= 1.)).all()):
        raise ValueError('Invalid conditional distribution')
    shift = -scale*np.log(np.maximum(1.-2.*mass, np.finfo(float).tiny))
    return np.where(mass >= .5, 0., np.sign(location)*np.maximum(abs(location)-shift, 0.))


def strata(core):
    """Fixed cut points, independent of assay outcomes and the receiving gene set."""
    length, gc = core[:,0], core[:,8]
    a = np.searchsorted([1000, 2000, 3000, 5000, 8000], length)
    b = np.searchsorted([.40, .45, .50, .55, .60], gc)
    return np.where(np.isfinite(length+gc), 6*a+b, -1)


def permutation(core):
    labels = strata(core)
    rng = np.random.default_rng(765)
    order = np.arange(len(core))
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        order[indices] = rng.permutation(indices)
    return order


def annotations(attrs, source, fit):
    """Keep 312 numerical features and five flags. The rest are repeated masks."""
    packed = design(*attrs, fit).matrix
    n = packed.shape[1]//2
    # Core columns in 740 are arranged by region, in a different order than 708.
    flags = packed[:,n+np.array([0,7,15,8,10])]
    measured = standardize(source, fit)[:,:source.shape[1]]
    return np.column_stack((packed[:,:16], flags, measured)), packed[:,16:n].copy()


def other_gap(x):
    return np.column_stack([x[:,np.arange(x.shape[1]) != k,2].mean(1)
                            for k in range(x.shape[1])])


class Distribution(nn.Module):
    """Share evidence between the point mass, nonzero distribution and auxiliary tasks."""
    def __init__(self, assay, core, regional, mode):
        super().__init__()
        self.mode = mode
        self.assay = nn.Linear(assay,32)
        self.core = nn.Linear(core,32)
        self.regional = nn.Sequential(nn.Dropout(.25), nn.Linear(regional,32))
        self.output = nn.Sequential(nn.Linear(96,48), nn.SiLU(), nn.Dropout(.1),
                                    nn.Linear(48,24), nn.SiLU(), nn.Linear(24,7))

    def forward(self, assay, core, regional):
        context = self.assay(assay)
        regions = self.regional(regional)
        if self.mode == 'core':
            regions = torch.zeros_like(regions)
        evidence = self.core(core)+.32*regions
        return self.output(torch.cat((F.silu(context), F.silu(evidence),
                                      evidence*torch.tanh(context)),dim=1))


def objective(output, labels, mode):
    """Logistic NLL with exact zeros scored separately. Standardized units throughout."""
    y = labels[:,0]
    scale = .035+F.softplus(output[:,1])
    residual = (y-output[:,0])/scale
    logistic = torch.log(scale)+F.softplus(residual)+F.softplus(-residual)
    detected = y != 0.
    logloss = F.binary_cross_entropy_with_logits(output[:,2], (~detected).float())
    loss = logloss+(logistic*detected).mean()+.55*(y-output[:,3]).abs().mean()
    if mode != 'no_aux':
        loss = loss+.40*F.smooth_l1_loss(output[:,4:], labels[:,1:], beta=.25)
    return loss


def decode(raw):
    loc = raw[:,0].double().numpy()
    width = (.035+F.softplus(raw[:,1])).double().numpy()
    zero = raw[:,2].sigmoid().double().numpy()
    return np.column_stack((median(loc,width,zero),loc,raw[:,3].double().numpy()))


def network(blocks, response, mode, seed):
    """One view per gene per epoch. Cycling views avoids counting rotations as new genes."""
    torch.manual_seed(seed)
    n,r = response.shape[:2]
    targets = torch.tensor(response.reshape(n*r,-1), dtype=torch.float32)
    net = Distribution(*(x.shape[1] for x in blocks), mode)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.035)
    rng = np.random.default_rng(seed)
    offset = rng.integers(r,size=n)
    estimates = []
    for epoch in range(EPOCHS):
        if epoch == EPOCHS*3//4:
            optimizer.param_groups[0]['lr'] = .001
        net.train()
        order = rng.permutation(n)
        for start in range(0,n,384):
            rows = order[start:start+384]
            views = rows*r+(offset[rows]+epoch)%r
            optimizer.zero_grad(set_to_none=True)
            out = net(blocks[0][views], blocks[1][rows], blocks[2][rows])
            loss = objective(out, targets[views], mode)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.)
            optimizer.step()
        if epoch >= EPOCHS*3//4:
            net.eval()
            with torch.no_grad():
                estimates.append({k:v.clone() for k,v in net.state_dict().items()})
    net.load_state_dict({k:torch.stack([s[k] for s in estimates]).mean(0)
                         for k in estimates[0]})
    return net


def fit(train, attrs, source):
    """Build a predictor for one lower-state pair of genes outside the fitting set."""
    idx, x, labels = train['indices'], train['x'], train['labels']
    n,r = x.shape[:2]
    fit_mask = np.zeros(len(source), bool)
    fit_mask[idx] = True
    if n != fit_mask.sum() or x.shape != (n,r,6) or r not in (2,4):
        raise ValueError('Invalid fitting axis')
    core, regions = annotations(attrs, source, fit_mask)
    order = np.arange(len(source))
    for subset in (idx, np.flatnonzero(~fit_mask)):
        order[subset] = subset[permutation(attrs[0][subset])]
    # The assay transformation is fitted on training chromosomes and reused verbatim.
    features = _smooth_terms(x.reshape(n*r,6))
    center = features.mean(0)
    spread = features.std(0).clip(min=.05)

    def inputs(pair, rotations):
        obs = ((_smooth_terms(pair)-center)/spread).clip(-5.,5.)
        return np.column_stack((obs,np.eye(r)[rotations])).astype(np.float32)

    assay = inputs(x.reshape(n*r,6),np.tile(np.arange(r),n))
    y = labels['y']
    response = np.stack((y,labels['total'],labels['poly'],other_gap(x)),axis=2)
    scales = np.maximum(np.median(np.abs(response),axis=(0,1))*1.4826, .001)
    response = np.clip(response/scales,-25.,25.)
    tensors = [torch.from_numpy(v) for v in (assay,core[idx],regions[idx])]
    nets = {}
    if np.any(y != 0.):
        for mode in MODES:
            blocks = tensors.copy()
            if mode == 'permuted':
                blocks[2] = torch.from_numpy(regions[order[idx]])
            nets[mode] = [network(blocks,response,mode,seed) for seed in SEEDS]
    repeated = np.repeat(idx,r)
    conventional = np.column_stack((assay,core[repeated],regions[repeated]))
    linear = Ridge(alpha=1500.).fit(conventional,y.ravel())
    boost = XGBRegressor(objective='reg:absoluteerror', n_estimators=95, max_depth=4,
                         min_child_weight=60, learning_rate=.065, colsample_bytree=.65,
                         subsample=.9, max_bin=80, n_jobs=1, random_state=765,
                         tree_method='hist').fit(conventional,y.ravel())

    @torch.no_grad()
    def predict(rows, pair, rotation):
        if (rotation not in range(r) or pair.shape != (len(rows),6) or fit_mask[rows].any()
                or not np.isfinite(pair).all()):
            raise ValueError('Invalid query')
        obs = inputs(pair,np.full(len(rows),rotation))
        design = np.column_stack((obs,core[rows],regions[rows]))
        estimates = dict(linear=linear.predict(design),boost=boost.predict(design))
        for mode in MODES:
            if not nets:
                estimates[mode] = np.zeros((len(rows),3))
                continue
            selection = order[rows] if mode == 'permuted' else rows
            blocks = [torch.from_numpy(v) for v in (obs,core[rows],regions[selection])]
            estimates[mode] = np.mean([decode(net(*blocks)) for net in nets[mode]],0)*scales[0]
        return estimates
    return predict
