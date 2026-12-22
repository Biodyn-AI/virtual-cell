"""Conditional EGF prediction using profiles across cells, tissue and cultured lines."""
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn

from vhcell import systems_cis_dynamics as cis
from vhcell import systems_response_basis as basis

MODES = ('regulated','direct','no_lines','fixed_noise')
CONVENTIONAL = ('flat','ridge','boost','similarity')
NEW = MODES+CONVENTIONAL
EARLIER = ('basis_net','basis_no_regions','basis_separate','basis_direct','profile_boost',
           'profile_flat','profile_ridge')
BASE = NEW+EARLIER
STACKS = ('programs','linear_pool','conventional','without_regulated','previous_pool')
NAMES = STACKS+NEW


def components(x,train,count):
    """Project onto log-expression axes learned entirely on the fitting chromosomes."""
    fit = x[train]
    _,vectors = np.linalg.eigh(fit.T@fit)
    return x@vectors[:,-count:]


def views(inputs,profiles,line,train):
    def standard(x):
        return cis.standard(x,train).astype(np.float32)
    stats,relative = [np.column_stack(parts) for parts in zip(*map(basis.profile,profiles),strict=True)]
    general = standard(np.column_stack((inputs.general,stats)))
    normal = basis.context_features(relative,train).astype(np.float32)
    line_stats,residual = basis.profile(line)
    centered = standard(residual)
    pcs = components(centered,train,192)
    # Retain low-variance axes without amplifying them as strongly as full whitening.
    tempered = standard(pcs)*np.sqrt(pcs[train].std(0).clip(.01))
    lines = np.column_stack((standard(line_stats),tempered))
    return general,standard(inputs.unfiltered),normal,lines


def landmarks(blocks,train,count=512):
    """Laplacian similarity to a common set of training genes, with equal view mass."""
    ids = np.random.default_rng(856).permutation(np.flatnonzero(train))[:count]
    squared = np.zeros((len(train),len(ids)),np.float32)
    for x in blocks:
        norm = np.linalg.norm(x,axis=1,keepdims=True)
        z = x/np.maximum(norm,1.e-6)
        ss = (z*z).sum(1)
        squared += (ss[:,None]+ss[ids]-2*z@z[ids].T)/len(blocks)
    return np.exp(-np.sqrt(np.maximum(squared,0.)))


class Regulation(nn.Module):
    """Gate the expression program by promoter state and the gene's baseline context."""
    def __init__(self,widths,clocks):
        super().__init__()
        self.encode = nn.ModuleList(nn.Sequential(nn.Dropout(p),nn.Linear(d,48))
            for d,p in zip(widths,(.04,.18,.12,.12),strict=True))
        self.mix = nn.Sequential(nn.Linear(48*4,96),nn.SiLU(),nn.Dropout(.18),
                                 nn.Linear(96,64),nn.SiLU())
        self.drive = nn.Linear(64,7*4)
        self.readout = nn.Linear(64,clocks)
        self.noise = nn.Linear(64,clocks)

    def forward(self,blocks,kernel,ids,scale,mode):
        main,promoter,normal,line = (layer(u) for layer,u in zip(self.encode,blocks,strict=True))
        if mode=='no_lines':
            line = torch.zeros_like(line)
        gate = torch.sigmoid(main+promoter)
        h = self.mix(torch.cat([main,promoter,normal*gate,line*gate],1))
        center = scale*self.readout(h)
        if mode!='direct':
            center = center+basis.integrate(self.drive(h).view(-1,7,4),kernel,ids,True)
        return center,2.*torch.tanh(self.noise(h)/2.)


def predict(mode,blocks,kernel,ids,y,train,seeds,epochs):
    target = y[train]
    median = np.nanmedian(target,0)
    mad = np.maximum(.025,np.nanmedian(abs(target-median),0))
    fit = torch.as_tensor(np.flatnonzero(train))
    hold = torch.as_tensor(np.flatnonzero(~train))
    observed = np.isfinite(target)
    def tensor(v):
        return torch.as_tensor(v,dtype=torch.float32)
    x = [tensor(v) for v in blocks]
    kernel,ids = tensor(kernel),torch.as_tensor(ids)
    weight = tensor(observed/observed.mean(0))
    scale = tensor(mad)
    residual = tensor(np.nan_to_num(target-median))
    estimates = []
    for seed in seeds:
        torch.manual_seed(seed)
        network = Regulation([v.shape[1] for v in x],y.shape[1])
        opt = torch.optim.AdamW(network.parameters(),lr=.003,weight_decay=.06)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.0002)
        def apply(idx):
            return network([v[idx] for v in x],kernel[idx],ids,scale,mode)
        for _ in range(epochs):
            network.train()
            for batch in torch.randperm(len(fit)).split(512):
                pred,log_noise = apply(fit[batch])
                error = (pred-residual[batch])/scale
                penalty = torch.sqrt(error.square()+.06**2)
                if mode!='fixed_noise':
                    # The absolute term retains direct pressure on error in noisy genes.
                    penalty = .4*penalty+.6*(log_noise+penalty*torch.exp(-log_noise))
                loss = (penalty*weight[batch]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(),2.)
                opt.step()
            scheduler.step()
        network.eval()
        with torch.no_grad():
            estimates.append(apply(hold)[0].numpy()+median)
    return np.mean(estimates,0)


def fit(inputs,profiles,line,y,train,seeds=(856,1856,2856),epochs=16,trees=100,guard=lambda:None):
    if (train.dtype!=bool or train.shape!=(len(y),) or train.all() or y.shape!=(len(train),17)
            or not np.isnan(y[~train]).all() or np.isinf(y).any()
            or np.any(np.isfinite(y[train]).sum(0)<2)):
        raise ValueError('Leaking chromosome or missing clock')
    order = {k:i for i,k in enumerate(dict.fromkeys(inputs.series))}
    ids = np.array([order[v] for v in inputs.series])
    if len(order)!=6:
        raise ValueError('Expected six programs')
    blocks = views(inputs,profiles,line,train)
    kernel = basis.pulses(inputs.processing,inputs.half,inputs.minutes)
    estimates = {}
    for mode in MODES:
        guard()
        estimates[mode] = predict(mode,blocks,kernel,ids,y,train,seeds,epochs)
    x = np.column_stack(blocks)
    estimates['flat'] = cis.network('flat',x,np.empty((len(x),0)),kernel,train,y,seeds,epochs)
    estimates['ridge'],estimates['boost'] = cis.conventional(x,y,train,trees,guard)
    z = cis.standard(landmarks(blocks,train),train)
    estimates['similarity'] = np.empty_like(y[~train])
    for j in range(y.shape[1]):
        ok = train&np.isfinite(y[:,j])
        u,v = z[ok],y[ok,j]
        mean = np.median(v)
        cap = max(.1,6.*np.median(abs(v-mean)))
        beta = np.linalg.solve(u.T@u+.1*len(v)*np.eye(u.shape[1]),u.T@(v-mean).clip(-cap,cap))
        estimates['similarity'][:,j] = mean+z[~train]@beta
    return estimates


def crossfit(fold,outer,parts):
    """Gather predictions from disjoint pair fits, discarding the outer rows."""
    missing = {''.join(map(str,sorted((outer,k)))) for k in range(4) if k!=outer}
    out = np.full((len(BASE),len(fold),17),np.nan)
    for key,ids,pred in parts:
        if (key not in missing or pred.shape!=(len(BASE),len(ids),17)
                or not np.array_equal(ids,np.flatnonzero(np.isin(fold,list(map(int,key)))))):
            raise ValueError('Mismatched calibration rows')
        missing.remove(key)
        inner = fold[ids]!=outer
        out[:,ids[inner]] = pred[:,inner]
    if missing or not np.isfinite(out[:,fold!=outer]).all():
        raise ValueError('Incomplete inner predictions')
    return out[:,fold!=outer]


def pool(inner,outer,y,adaptive=True):
    """Learn a cross-fitted response curve, with limited clock-specific weight drift."""
    if (inner.shape[1:]!=y.shape or outer.shape[::2]!=inner.shape[::2]
            or not np.isfinite(inner).all() or not np.isfinite(outer).all()
            or np.isinf(y).any() or not np.isfinite(y).any(0).all()):
        raise ValueError('Invalid calibration panel')
    center = np.nanmedian(y,0)
    scale = np.maximum(.00001,np.nanmedian(abs(y-center),0))
    def features(p):
        z = (p-center)/scale
        # The consensus amplitude is known at prediction time. Saturation prevents
        # a single extrapolating learner from controlling the large-change slope.
        mean = z.mean(0,keepdims=True)
        if adaptive:
            z = np.concatenate((z,mean*np.tanh(abs(mean))))
        return np.concatenate((z,np.ones_like(mean)))
    x = features(inner)
    target = np.nan_to_num((y-center)/scale)
    observed = np.isfinite(y)
    mass = observed/observed.sum(0)
    prior = np.zeros((len(x),y.shape[1]))
    prior[:len(inner)] = 1./len(inner)
    penalty = np.full_like(prior,.002)
    penalty[-1] = .05
    def objective(flat):
        w = flat.reshape(prior.shape)
        errors = np.einsum('kd,knd->nd',w,x)-target
        rho = np.sqrt(errors**2+.035**2)
        shift = w-w.mean(1,keepdims=True)
        loss = np.sum(mass*rho)+np.sum(penalty*(w-prior)**2+.008*shift**2)
        grad = np.einsum('knd,nd->kd',x,mass*errors/rho)+2*penalty*(w-prior)+.016*shift
        return loss,grad.ravel()
    fit = minimize(objective,prior.ravel(),method='L-BFGS-B',jac=True,
                   options={'maxiter':600,'ftol':1.e-10,'gtol':1.e-6})
    if not fit.success:
        raise ArithmeticError(fit.message)
    w = fit.x.reshape(prior.shape)
    out = center+scale*np.einsum('kd,knd->nd',w,features(outer))
    return out,dict(success=True,weights=w.tolist(),max_gradient=float(abs(fit.jac).max()))


def combine(inner,outer,y):
    sets = (BASE,BASE,(*CONVENTIONAL,'profile_boost','profile_flat','profile_ridge'),
            tuple(v for v in BASE if v!='regulated'),EARLIER)
    predictions,notes = [],{}
    for name,members in zip(STACKS,sets,strict=True):
        ids = [BASE.index(k) for k in members]
        p,info = pool(inner[ids],outer[ids],y,name!='linear_pool')
        predictions.append(p)
        notes[name] = dict(members=members,**info)
    return np.concatenate((np.stack(predictions),outer[:len(NEW)])),notes
