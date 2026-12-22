"""Historical-only mixture forecasts of input versus polysome RNA redistribution."""
import numpy as np
from scipy.special import expit
import torch
from torch import nn
from torch.nn import functional as F

from vhcell.systems_polysomes_context import _smooth_terms


METHODS = ['transport_'+name for name in (
    'median','matched','all','no_atlas','no_sequence','assay','flat','gap','shrunk','joint')]
MODES = ('full','no_atlas','no_sequence','assay')
SEEDS = (818,1818)


def median(weights,dist):
    """Invert a gene-wise mixture of zero atoms and continuous logistic laws."""
    if (weights.ndim!=2 or dist.shape!=weights.shape+(3,) or not np.isfinite(dist).all()
            or np.any(weights<0.) or not np.allclose(weights.sum(0),1.,rtol=0.,atol=1.e-10)
            or np.any((dist[:,:,0]<0.)|(dist[:,:,0]>1.)) or np.any(dist[:,:,2]<=0.)):
        raise ValueError('Invalid mixture')
    atom,center,scale = np.moveaxis(dist,2,0)
    zero = (atom*weights).sum(0)
    continuous = (1.-atom)*weights
    left = (continuous*expit(-center/scale)).sum(0)
    hit = (left<=.5)&(left+zero>=.5)
    low = np.minimum(center.min(0),0.)
    high = np.maximum(center.max(0),0.)
    # Each component median is bounded by zero and its own location.
    for _ in range(42):
        mid = (low+high)*.5
        below = (continuous*expit((mid-center)/scale)).sum(0)+zero*(mid>=0.) < .5
        low,high = np.where(below,mid,low),np.where(below,high,mid)
    return np.where(hit,0.,(low+high)*.5)


def weights(sim,task,nseed):
    if (task not in ('drug','state') or sim.ndim!=2 or sim.shape[0]!=6 or nseed<1
            or not np.isfinite(sim).all() or np.any((sim<.25)|(sim>1.))):
        raise ValueError('Unknown history or incompatible matching scores')
    equal = np.full(sim.shape,1./6)
    domain = np.zeros_like(equal)
    start = 4 if task=='drug' else 0
    domain[start:start+2] = .5
    weighted = (equal+domain)*sim
    weighted /= weighted.sum(0)
    return tuple(np.repeat(w/nseed,nseed,axis=0) for w in (weighted,domain,equal))


def combine(variants,sim,task,nseed):
    w,matched,uniform = weights(sim,task,nseed)
    full = variants['full']
    law = full[:,:,:3]
    primary = median(w,law)
    gap = (w*full[:,:,3]).sum(0)
    flat = (w*full[:,:,4]).sum(0)
    omitted = [median(w,variants[key][:,:,:3]) for key in MODES[1:]]
    return np.stack((primary,median(matched,law),median(uniform,law),*omitted,flat,
                     gap,.5*primary,.5*(primary+gap)))


class Response(nn.Module):
    """A hurdle distribution with a direct contrast and four auxiliary quantities."""
    def __init__(self,widths,flat):
        super().__init__()
        self.flat = flat
        if not flat:
            self.encoders = nn.ModuleList(nn.Linear(width,32) for width in widths)
        n = sum(widths) if flat else (len(widths)+1)*32
        self.hidden = nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Dropout(.15),
                                    nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1 if flat else 7))

    def forward(self,blocks):
        if self.flat:
            return self.hidden(torch.cat(blocks,1))
        obs,*prior = [layer(v) for layer,v in zip(self.encoders,blocks,strict=True)]
        cross = torch.tanh(obs)*sum(prior) if prior else torch.tanh(obs)
        return self.hidden(torch.cat([F.silu(obs),*map(F.silu,prior),cross],1))


def objective(out,target):
    y = target[:,0]
    if out.shape[1]==1:
        return (y-out[:,0]).abs().mean()
    mass,location,raw_scale = out[:,:3].unbind(1)
    width = F.softplus(raw_scale)+.03
    z = (y-location)/width
    # Stable negative log likelihood. Zeros contribute only to the Bernoulli term.
    hurdle = F.binary_cross_entropy_with_logits(mass,(y==0.).float())
    density = width.log()+F.softplus(z)+F.softplus(-z)
    auxiliary = F.smooth_l1_loss(out[:,3:],target[:,1:],beta=.25)
    return hurdle+(density*(y!=0.)).mean()+.5*(y-location).abs().mean()+.75*auxiliary


def blocks(mode,assay,sequence,atlas):
    selected = [assay]
    if mode not in ('no_sequence','assay'):
        selected.append(sequence)
    if mode not in ('no_atlas','assay'):
        selected.append(atlas)
    return selected


def make_net(inputs,mode):
    return Response([v.shape[-1] for v in inputs],mode=='flat')


def train(inputs,targets,mode,seed,epochs):
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    net = make_net(inputs,mode)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.035)
    n,r = targets.shape[:2]
    offset = gen.integers(r,size=n)
    for epoch in range(epochs):
        if epoch==epochs*3//4:
            optimizer.param_groups[0]['lr'] = .001
        order = gen.permutation(n)
        for start in range(0,n,512):
            rows = order[start:start+512]
            k = (offset[rows]+epoch)%r
            out = net([inputs[0][rows,k],*(v[rows] for v in inputs[1:])])
            loss = objective(out,targets[rows,k])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
    return net.state_dict()


def tensor(values):
    return torch.as_tensor(values,dtype=torch.float32)


def fit(axis,x,y,refs,seeds=SEEDS,epochs=15):
    """Fit one historical source. Persist all standardization and learned parameters."""
    n,r = x.shape[:2]
    if (x.shape!=(len(axis),r,6) or r not in (2,3,4) or y.shape!=(n,r,5)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.all(axis[1:]>axis[:-1]) or not 0<=axis[0]<=axis[-1]<len(refs[0])):
        raise ValueError('Invalid historical source')
    obs = _smooth_terms(x.reshape(n*r,6))
    center,spread = obs.mean(0),obs.std(0).clip(min=.05)
    assay = tensor(((obs-center)/spread).clip(-5.,5.).reshape(n,r,-1))
    scales = np.maximum(.001,1.4826*np.median(np.abs(y),axis=(0,1)))
    targets = tensor(np.clip(y/scales,-25.,25.))
    typical = np.full((len(refs[0]),2),np.nan)
    typical[axis] = np.median(x[:,:,:2],axis=1)
    fits = {}
    for mode in (*MODES,'flat'):
        inputs = blocks(mode,assay,*(tensor(v[axis]) for v in refs))
        fits[mode] = [train(inputs,targets,mode,seed,epochs) for seed in seeds]
    return dict(center=torch.from_numpy(center),spread=torch.from_numpy(spread),
                typical=torch.from_numpy(typical),scales=torch.from_numpy(scales),fits=fits)


@torch.no_grad()
def evaluate(state,axis,pair,refs):
    """Only one control measurement per gene enters the target-side forward pass."""
    if pair.shape!=(len(axis),6) or not np.isfinite(pair).all():
        raise ValueError('Expected one control view')
    center,spread,scales,typical = (state[k].numpy() for k in ('center','spread','scales','typical'))
    assay = tensor(((_smooth_terms(pair)-center)/spread).clip(-5.,5.))
    dist = np.abs(pair[:,:2]-typical[axis]).mean(1)
    similarity = .25+.75*np.exp(-np.nan_to_num(dist,nan=np.inf))
    attrs = [tensor(v[axis]) for v in refs]
    outputs = {}
    for mode,states in state['fits'].items():
        inputs = blocks(mode,assay,*attrs)
        net = make_net(inputs,mode).eval()
        estimates = []
        for weights_ in states:
            net.load_state_dict(weights_)
            estimates.append(net(inputs).numpy().astype(float))
        outputs[mode] = np.stack(estimates)
    decoded = {}
    for mode in MODES:
        z = outputs[mode]
        # The plain network uses every block. Never attach it to the ablated laws.
        flat = outputs['flat'][:,:,0]*scales[0] if mode=='full' else np.zeros(z.shape[:2])
        decoded[mode] = np.stack((expit(z[:,:,0]),z[:,:,1]*scales[0],
                                  (.03+np.logaddexp(0.,z[:,:,2]))*scales[0],
                                  z[:,:,5]*scales[3]-z[:,:,6]*scales[4],flat),axis=-1)
    return decoded,similarity
