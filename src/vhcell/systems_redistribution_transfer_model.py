"""Study 822. Decompose a control measurement into a cross-gene prediction and residual."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vhcell.systems_polysomes_context import _smooth_terms


MODES = ('full','no_atlas','no_sequence','assay','permuted','unscaled')
METHODS = ['transfer_'+name for name in ('reliability','context','uniform',*MODES[1:])]


def basis(refs,mode):
    """Compress only public reference features. Retain the same coordinates across studies."""
    if mode not in MODES:
        raise ValueError('Unknown biological feature block')
    n = len(refs[0])
    if mode=='assay':
        return np.empty((n,0))
    key = {'no_atlas':[0],'no_sequence':[1]}.get(mode,[0,1])
    v = np.column_stack([refs[j] for j in key]).astype(float)
    v -= v.mean(0)
    values,vectors = np.linalg.eigh(v.T@v/n)
    keep = np.flatnonzero(values>1.e-6)[-96:]
    reduced = ((v@vectors[:,keep])/np.sqrt(values[keep])).clip(-5.,5.)
    if mode=='permuted':
        reduced = reduced[np.random.default_rng(822).permutation(n)]
    return reduced


def project(features,responses,groups,penalty=1200.):
    """Ridge using other chromosome groups. Each label is a control measurement."""
    out = np.zeros_like(responses,dtype=float)
    if features.shape[1]:
        ridge = penalty*np.eye(features.shape[1])
        for k in range(4):
            keep = groups!=k
            a = features[keep]
            coef = np.linalg.solve(a.T@a+ridge,a.T@responses[keep])
            out[~keep] = features[~keep]@coef
    return out


def calibrate(x,groups):
    """Estimate location and dispersion of the gap conditional on control abundance."""
    bins = np.searchsorted([-3.,-2.,-1.,-.5,0.,.5,1.,2.,3.],x[:,:2].mean(1))
    center = np.empty(len(x))
    spread = np.empty(len(x))
    for k in range(4):
        for level in np.unique(bins[groups==k]):
            hold = (bins==level)&(groups==k)
            fit = (bins==level)&(groups!=k)
            values = x[fit if fit.sum()>=16 else groups!=k,2]
            loc = np.median(values)
            center[hold] = loc
            spread[hold] = max(.12,1.4826*np.median(np.abs(values-loc)))
    return center,spread


def descriptor(x,groups,pca):
    if (x.shape!=(len(groups),6) or len(pca)!=len(x) or set(groups)!=set(range(4))
            or not np.isfinite(x).all() or not np.isfinite(pca).all()):
        raise ValueError('Invalid single control view')
    center,spread = calibrate(x,groups)
    abundance = x[:,:2].mean(1)
    z = ((x[:,2]-center)/spread).clip(-5.,5.)
    gap,level = project(pca,np.column_stack((z,abundance)),groups).T
    # Reliability is a panel descriptor. It is not a measured biological variance.
    corr = np.corrcoef(gap,z)[0,1] if gap.std()>1.e-6 and z.std()>1.e-6 else 0.
    stats = np.array([np.median(np.log(spread)),np.median(abundance),abundance.std(),
                      x[:,3:5].mean(),corr])
    inputs = np.column_stack((_smooth_terms(x),center,np.log(spread),z,gap,z-gap,
                              abundance-level,level,z*gap,gap*abundance,pca))
    return inputs.astype(np.float32),spread,stats


def weights(stats,sources,task):
    """Bound the influence of a historical source dissimilar in control space."""
    if (task not in ('drug','state') or stats.shape!=(5,) or sources.shape!=(6,5)
            or not np.isfinite(stats).all() or not np.isfinite(sources).all()):
        raise ValueError('Unregistered source or task')
    matched = np.zeros(6)
    start = 4 if task=='drug' else 0
    matched[start:start+2] = .5
    uniform = np.full(6,1./6)
    prior = .5*(uniform+matched)
    units = np.maximum(sources.std(0),[.25,.25,.25,.05,.1])
    distance = np.mean(((stats-sources)/units)**2,axis=1)
    affinity = .15+.85*np.exp(-.5*distance)
    return prior*affinity/(prior@affinity),prior,uniform


def network(width):
    return nn.Sequential(nn.Linear(width+6,64),nn.SiLU(),nn.Dropout(.15),
                         nn.Linear(64,32),nn.SiLU(),nn.Linear(32,3))


def pool(observations,pca,scale):
    features,targets,fingerprints = [],[],[]
    for axis,groups,x,y in observations:
        if (x.ndim!=3 or x.shape[0]!=len(axis) or x.shape[1] not in (2,3,4)
                or y.shape!=(*x.shape[:2],5) or not np.isfinite(y).all()):
            raise ValueError('Invalid historical assay')
        views = [descriptor(view,groups,pca[axis]) for view in x.transpose(1,0,2)]
        features.append(np.stack([v[0] for v in views],axis=1))
        widths = np.column_stack([v[1] for v in views])
        signed = y[:,:,[0,3,4]]
        targets.append(signed/widths[:,:,None] if scale else signed)
        fingerprints.append(np.mean([v[2] for v in views],axis=0))
    return features,targets,np.array(fingerprints)


def train(sources,width,seed,epochs,budget):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = network(width)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.025)
    offset = [rng.integers(len(v[0]),size=len(v)) for v,_ in sources]
    codes = torch.eye(6)
    # One rotation per selected gene. No source has more training weight due to
    # extra replicates or broader coverage.
    count = min(budget,min(len(v) for v,_ in sources))
    for epoch in range(epochs):
        if epoch==epochs*3//4:
            optimizer.param_groups[0]['lr'] = .0008
        selected = [rng.permutation(len(v))[:count] for v,_ in sources]
        for start in range(0,count,128):
            batch,labels = [],[]
            for j,(obs,targets) in enumerate(sources):
                rows = selected[j][start:start+128]
                k = (offset[j][rows]+epoch)%obs.shape[1]
                batch.append(torch.cat([obs[rows,k],codes[j].expand(len(rows),-1)],1))
                labels.append(targets[rows,k])
            out = net(torch.cat(batch))
            truth = torch.cat(labels)
            gap = out[:,1]-out[:,2]
            loss = ((out[:,0]-truth[:,0]).abs().mean()
                    +.35*F.smooth_l1_loss(out[:,1:],truth[:,1:],beta=.25)
                    +.25*F.smooth_l1_loss(gap,truth[:,0],beta=.2))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=True)
            optimizer.step()
    return net.state_dict()


def fit(observations,pca,mode,seeds=(822,1822),epochs=16,budget=12288):
    if mode not in MODES or len(observations)!=6:
        raise ValueError('Expected six historical experiments')
    scaled = mode!='unscaled'
    features,targets,stats = pool(observations,pca,scaled)
    # Source means have equal mass regardless of gene or replicate count.
    center = np.mean([x.mean(axis=(0,1),dtype=float) for x in features],axis=0)
    variance = np.mean([((x-center)**2).mean(axis=(0,1)) for x in features],axis=0)
    spread = np.sqrt(variance).clip(min=.05)
    unit = max(.03,np.median([np.median(abs(y[:,:,0])) for y in targets]))
    sources = [(torch.tensor(((x-center)/spread).clip(-5.,5.),dtype=torch.float32),
                torch.tensor((y/unit).clip(-20.,20.),dtype=torch.float32))
               for x,y in zip(features,targets,strict=True)]
    nets = [train(sources,len(center),seed,epochs,budget) for seed in seeds]
    return dict(nets=nets,center=torch.from_numpy(center),spread=torch.from_numpy(spread),
                scaled=scaled,unit=float(unit),fingerprints=torch.from_numpy(stats))


@torch.no_grad()
def predict(state,query,task):
    inputs,width,stats = query
    mix = np.stack(weights(stats,state['fingerprints'].numpy(),task))
    x = (inputs-state['center'].numpy())/state['spread'].numpy()
    obs = torch.tensor(x.clip(-5.,5.),dtype=torch.float32)
    net = network(x.shape[1]).eval()
    values = np.zeros((6,len(x)))
    for params in state['nets']:
        net.load_state_dict(params)
        for j,code in enumerate(torch.eye(6)):
            out = net(torch.cat((obs,code.expand(len(obs),-1)),1)).numpy()
            values[j] += .75*out[:,0]+.25*(out[:,1]-out[:,2])
    signed = (mix@values)*(state['unit']/len(state['nets']))
    return signed*width if state['scaled'] else signed
