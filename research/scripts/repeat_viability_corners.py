"""Interpolate the five intermediate viability readings from four corner wells."""
import numpy as np
from scipy.optimize import minimize
import torch
from torch import nn
from scripts.repeat_viability_diagonal import base
from scripts.repeat_viability_joint import _features, weights
from scripts.repeat_viability_screen_rule import classify


OBSERVED = np.array([0, 2, 6, 8])
MISSING = np.array([1, 3, 4, 5, 7])
SWAP_OBSERVED = np.array([0, 2, 1, 3])
SWAP_MISSING = np.array([1, 0, 2, 4, 3])
MODES = ('corner_blind', 'corner_observed', 'corner_rank', 'corner_unshrunk',
         'corner_gp', 'corner_fixed', 'corner_effect')


def read_corners(stream, n, indices):
    """Only decode selected corner numbers from a row-major NPY stream."""
    if np.lib.format.read_magic(stream) != (1, 0):
        raise ValueError('Unexpected NPY version')
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if shape != (n, 3, 3) or fortran or dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('Unexpected grid layout')
    if (indices.ndim != 1 or indices.dtype.kind != 'i' or not len(indices)
            or indices[0] < 0 or indices[-1] >= n or np.any(np.diff(indices) <= 0)):
        raise ValueError('Require increasing unique rows')
    result = np.empty((len(indices), 4))
    position = 0
    for i, index in enumerate(indices):
        for j, k in enumerate(OBSERVED):
            offset = int(index)*9 + int(k)
            skip = (offset-position)*dtype.itemsize
            if len(stream.read(skip)) != skip:
                raise ValueError('Unexpected end of stream')
            result[i, j] = np.frombuffer(stream.read(dtype.itemsize), dtype=dtype, count=1)[0]
            position = offset + 1
    if not np.isfinite(result).all():
        raise ValueError('Missing corner')
    return result


def corners(y):
    return y.reshape(len(y), 9)[:, OBSERVED]


def hidden(y):
    return y.reshape(len(y), 9)[:, MISSING]


def product(x):
    return x[:, 0, :, None]*x[:, 1, None, :]/100.


def augment(x, d):
    if (x.shape != (len(x), 2, 3) or d.shape != (len(x), 4) or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(d).all()):
        raise ValueError('Six singles and four corners required')
    return np.column_stack((np.concatenate([x, x[:, ::-1]]).reshape(-1, 6),
                            np.concatenate([d, d[:, SWAP_OBSERVED]])))


def combine(predictions, x, residual):
    if predictions.shape != (2*len(x), 5) or not np.isfinite(predictions).all():
        raise ValueError('Need both orientations of five intermediate wells')
    direct, reverse = np.split(predictions, 2)
    estimate = .5*(direct + reverse[:, SWAP_MISSING])
    return estimate + hidden(product(x)) if residual else estimate


def tabular(x, y, q, d):
    source, query = augment(x, corners(y)), augment(q, d)
    for mode, grid in [('raw', y), ('residual', y-product(x))]:
        target = hidden(np.concatenate([grid, grid.transpose(0, 2, 1)]))
        yield source, target, query, mode


def coordinate(x, mode):
    """Move the middle coordinate toward rank when the measured decline is weak."""
    if mode == 'rank':
        return np.full((len(x), 2), .5)
    a, b, c = x.astype(float).transpose(2, 0, 1)
    span = a-c
    position = np.divide(a-b, span, out=np.full_like(a, .5), where=span>0.).clip(0., 1.)
    if mode == 'unshrunk':
        return position
    if mode != 'effect':
        raise ValueError('Unknown interpolation rule')
    outside = np.maximum(0., np.maximum(c-b, b-a))
    return .5 + (position-.5)*span**2/(span**2 + 100. + 4.*outside**2)


def bilinear(x, mode):
    u = coordinate(x, mode)
    coords = np.stack((np.zeros_like(u), u, np.ones_like(u)), axis=2)
    i, j = np.unravel_index(MISSING, (3, 3))
    left, right = coords[:, 0, i], coords[:, 1, j]
    return np.stack(((1.-left)*(1.-right), (1.-left)*right, left*(1.-right), left*right), axis=2)


def geometry(x):
    """Distances from all wells to the four observed corners."""
    i, j = np.unravel_index(np.arange(9), (3, 3))
    row, col = i[OBSERVED], j[OBSERVED]
    rank = (i[:, None]-row)**2 + (j[:, None]-col)**2
    effect = ((x[:, 0, i, None]-x[:, 0, row][:, None, :])**2
              + (x[:, 1, j, None]-x[:, 1, col][:, None, :])**2)
    return torch.tensor(rank, dtype=torch.float64), torch.tensor(effect, dtype=torch.float64)


def kernel(theta, distances):
    """Study 343 Matérn interpolation with a four-by-four measurement system."""
    rank, effect = distances
    distance = rank.expand(len(effect), -1, -1)/(1.5*theta[0].exp()).square() + 1.e-12
    if len(theta) == 3:
        distance = distance + effect/(25.*theta[1].exp()).square()
    r = torch.sqrt(distance)
    K = (1.+r)*torch.exp(-r)
    system = K[:, OBSERVED] + .25*theta[-1].exp()*torch.eye(4, dtype=torch.float64)
    return torch.linalg.solve(system, K[:, MISSING].transpose(1, 2)).transpose(1, 2)


def gp(x, theta):
    return kernel(torch.as_tensor(theta, dtype=torch.float64), geometry(x)).numpy()


def learn_kernel(x, y, pair, site, dimensions):
    distances = geometry(x)
    residual = y-base(x)
    anchors = torch.tensor(corners(residual))
    target = torch.tensor(hidden(residual))
    mass = torch.tensor(weights(pair, site))

    def cost(params):
        theta = torch.tensor(params, dtype=torch.float64, requires_grad=True)
        w = kernel(theta, distances)
        errors = (w*anchors[:, None]).sum(2)-target
        loss = mass@torch.sqrt(1.+errors.square()).mean(1)+.025*theta.square().sum()
        loss.backward()
        return loss.item(), theta.grad.numpy().copy()

    zero = np.zeros(dimensions)
    fit = minimize(cost, zero, jac=True, method='L-BFGS-B', bounds=[(-3., 3.)]*dimensions,
                   options=dict(maxiter=200, ftol=1.e-13, gtol=1.e-8))
    finite = np.array([(cost(fit.x+axis*1.e-5)[0]-cost(fit.x-axis*1.e-5)[0])/2.e-5
                       for axis in np.eye(dimensions)])
    error = float(abs(fit.jac-finite).max())
    if not fit.success or not error < 1.e-6:
        raise RuntimeError(f'Kernel fit failed {fit.message}, derivative error {error}')
    return dict(theta=fit.x.tolist(), cost=fit.fun, initial=cost(zero)[0],
                gradient=fit.jac.tolist(), derivative_error=error, message=str(fit.message))


def _inputs(x, d, site, mode, theta):
    if mode not in MODES or d.shape != (len(x), 4) or not np.isfinite(d).all():
        raise ValueError('Need a known mode and four finite corners')
    initial = base(x)
    _, original = _features(np.ascontiguousarray(x), site, 'joint')
    original = original.reshape(2, len(x), 9, 16)[:, :, MISSING]
    extra = np.zeros((len(x), 5, 14))
    if mode != 'corner_blind':
        departures = d-corners(initial)
        extra[:, :, :4] = d[:, None]/100.-.75
        extra[:, :, 4:8] = departures[:, None]/100.
        if mode != 'corner_observed':
            if mode in ('corner_gp', 'corner_fixed'):
                w = gp(x, np.zeros(3) if mode=='corner_fixed' else theta)
            else:
                w = bilinear(x, mode.removeprefix('corner_'))
            extra[:, :, 8:12] = w
            extra[:, :, 12] = (w*departures[:, None]).sum(2)/100.
            extra[:, :, 13] = (w*w).sum(2)
    start = hidden(initial)/100.+extra[:, :, 12]
    # The second branch represents a drug swap in the original target order.
    order = np.r_[SWAP_OBSERVED, SWAP_OBSERVED+4, SWAP_OBSERVED+8, 12, 13]
    both = torch.tensor(np.stack((extra, extra[:, :, order])), dtype=torch.float32)
    return torch.tensor(start, dtype=torch.float32), torch.cat((original, both), dim=3)


def _network():
    net = nn.Sequential(nn.Linear(30, 48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def fit(x, y, pair, site, mode, theta, *, steps=180, seeds=range(5540, 5548)):
    if y.shape != (len(x), 3, 3) or not np.isfinite(y).all() or steps < 1 or not seeds:
        raise ValueError('Require training grids and a positive schedule')
    start, features = _inputs(x, corners(y), site, mode, theta)
    target = torch.tensor(hidden(y)/100., dtype=torch.float32)
    mass = torch.tensor(weights(pair, site), dtype=torch.float32)
    states = []
    with torch.random.fork_rng(devices=[]):
        for seed in seeds:
            torch.manual_seed(seed)
            net = _network()
            optimizer = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.01)
            for _ in range(steps):
                errors = start+.25*net(features).squeeze(-1).mean(0)-target
                cost = mass @ torch.sqrt(errors.square()+.01**2).mean(1)
                optimizer.zero_grad(set_to_none=True)
                cost.backward()
                optimizer.step()
            states.append({k: v.numpy().copy() for k, v in net.state_dict().items()})
    return states


def predict(states, x, d, site, mode, theta):
    start, features = _inputs(x, d, site, mode, theta)
    values = []
    with torch.no_grad(), torch.random.fork_rng(devices=[]):
        net = _network()
        for state in states:
            net.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
            raw = start+.25*net(features).squeeze(-1).mean(0)
            values.append(raw.numpy().astype(float)*100.)
    pred = np.mean(values, axis=0)
    for label in np.unique(site):
        selection = site==label
        ceiling = 100. if classify(x[selection])==0. else None
        pred[selection] = pred[selection].clip(0., ceiling)
    return pred
