"""Complete a viability grid from single-agent readings and other measured grids."""
import numpy as np
import torch
from torch import nn

from scripts.repeat_viability_joint import _features, weights
from scripts.repeat_viability_transfer import references


def _groups(support, queries):
    """Exclude the entire line–pair group, as well as known shared plates."""
    for rows in (support, queries):
        n = len(rows['mono'])
        if (not n or rows['mono'].shape != (n, 2, 3) or not np.isfinite(rows['mono']).all()
                or any(rows[k].shape != (n,) for k in ('site','pair','line','plate'))):
            raise ValueError('Require aligned line, pair, plate and site keys')
    if support['grid'].shape != (len(support['mono']), 3, 3) or not np.isfinite(support['grid']).all():
        raise ValueError('Require complete support grids')
    for i, site in enumerate(queries['site']):
        allowed = support['site'] == site
        plate = queries['plate'][i]
        if plate:
            allowed &= support['plate'] != plate
        same_pair = support['pair'] == queries['pair'][i]
        same_line = support['line'] == queries['line'][i]
        yield allowed & same_pair & ~same_line, allowed & same_line & ~same_pair


def relatives(support, queries, *, residual=True):
    """Per-position templates for controls. Zero marks an empty residual group."""
    grid = support['grid']
    if residual:
        grid = grid - references(support['mono'])['product']
    estimates = np.zeros((2, len(queries['mono']), 3, 3))
    for i, groups in enumerate(_groups(support, queries)):
        for j, mask in enumerate(groups):
            if mask.any():
                values = grid[mask]
                if j == 1:
                    # Different pairs on a line have no common first drug.
                    values = np.concatenate([values, values.transpose(0,2,1)])
                estimates[j,i] = np.median(values, axis=0)
            elif not residual:
                raise ValueError('No support for a raw group template')
    return estimates


def _moments(values, mass):
    """Report location and dispersion, with the amount of contributing evidence."""
    w = mass/mass.sum()
    mean = np.tensordot(w, values, axes=1)
    spread = np.sqrt(np.tensordot(w, (values-mean)**2, axes=1))
    count = 1./np.dot(w,w)
    return np.stack(np.broadcast_arrays(mean, spread, np.log1p(count), mass.mean()), axis=-1)


def summaries(support, queries):
    """Share a line's average deviation without assuming aligned doses across pairs."""
    x = support['mono']
    ref = references(x)
    error = support['grid'] - ref['isotonic'] - (2/3)*(ref['product']-ref['bounded'])
    output = np.zeros((len(queries['mono']), 3, 3, 12))
    for i, (pair, line) in enumerate(_groups(support, queries)):
        if pair.any():
            distance = np.mean(abs(x[pair]-queries['mono'][i]), axis=(1,2))
            output[i,:,:,:4] = _moments(error[pair], np.ones(pair.sum()))
            output[i,:,:,4:8] = _moments(error[pair], np.exp(-distance/15.).clip(1.e-100))
        if line.any():
            value = error[line].mean((1,2))
            output[i,:,:,8:] = _moments(value, np.ones(line.sum()))
    return output


def inputs(rows, info, mode):
    if (mode not in ('no_context','no_start','no_pair','no_line','full')
            or info.shape != (len(rows['mono']),3,3,12) or not np.isfinite(info).all()):
        raise ValueError('Expected a known comparison and 12 finite summaries per position')
    start, features = _features(rows['mono'], rows['site'], 'joint')
    extra = info.copy()
    if mode in ('no_context','no_pair'):
        extra[:,:,:,:8] = 0.
    if mode in ('no_context','no_line'):
        extra[:,:,:,8:] = 0.
    if mode != 'no_start':
        # Reconstruct the effective counts before shrinkage, including empty groups.
        counts = np.expm1(extra[:,:,:,[6,10]])
        offset = (counts/(counts+3.) * extra[:,:,:,[4,8]] * [.5,.25]).sum(-1)
        start = start + torch.as_tensor(offset/100., dtype=start.dtype)
    extra /= np.tile([20.,20.,3.,1.],3)
    # Both original feature branches already have their outputs in the same order.
    added = torch.as_tensor(extra, dtype=features.dtype).expand(2,*extra.shape)
    return start, torch.cat([features,added],dim=-1)


def _net():
    net = nn.Sequential(nn.Linear(28,48), nn.SiLU(), nn.Linear(48,24), nn.SiLU(), nn.Linear(24,1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def _estimate(net, start, features):
    return start+.25*net(features).squeeze(-1).mean(0)


def learn(support, mode, *, steps=180, seeds=tuple(range(3240,3248)), sample_weight=None):
    """Every training example obtains its own context from other acquisitions."""
    if steps < 1 or not seeds:
        raise ValueError('Require a positive training schedule')
    args = inputs(support, summaries(support, support), mode)
    target = torch.tensor(support['grid']/100.,dtype=torch.float32)
    if sample_weight is None:
        sample_weight = weights(support['pair'], support['site'])
    if (np.shape(sample_weight) != (len(target),) or np.any(np.asarray(sample_weight) < 0)
            or not np.isclose(np.sum(sample_weight), 1.)):
        raise ValueError('Require a normalized nonnegative weight per support grid')
    mass = torch.tensor(sample_weight,dtype=torch.float32)
    states = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.manual_seed(seed)
            net = _net()
            optimizer = torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.01)
            for _ in range(steps):
                error = _estimate(net,*args)-target
                cost = torch.sqrt(error.square()+.01**2).mean((1,2))
                optimizer.zero_grad(set_to_none=True)
                (mass @ cost).backward()
                optimizer.step()
            states.append({k:v.numpy().copy() for k,v in net.state_dict().items()})
    return states


def predict(states, support, queries, mode):
    """Return viability points before the reporting convention is imposed."""
    args = inputs(queries,summaries(support,queries),mode)
    estimates = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        net = _net()
        for state in states:
            net.load_state_dict({k:torch.from_numpy(v) for k,v in state.items()})
            estimates.append(_estimate(net,*args).numpy().astype(float)*100.)
    return np.mean(estimates, axis=0)
