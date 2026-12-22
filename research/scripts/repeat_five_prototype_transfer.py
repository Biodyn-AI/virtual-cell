"""Transfer the frozen joint-protein models to cohorts with unequal query lengths."""
import numpy as np
import torch

from scripts import repeat_five_gating as gate
from scripts.repeat_five_cumulative import replay
from scripts.repeat_five_grid import cdf, overlap_check
from scripts.repeat_five_prototypes import METHODS, posterior, profiles, summaries

MODES = ('joint', 'disabled', 'local', 'pooled', 'rotated', 'first')


def _prepare(net, panels, paired):
    """Keep 128 measured rows per person together for the cohort solve and moments."""
    parts = [net.initial(x[None], y[None]) for x, y in zip(panels, paired, strict=True)]
    support = tuple(torch.cat([value[:, :128] for value in group]) for group in zip(*parts))
    common, local, history = net.update(*support, 3)
    error = replay(net, *support, history)
    a, b, _, labels = support
    membership, coords = net.components(4*torch.cat((a, b), dim=2), paired)
    moments = {}
    for mode in ('joint', 'local', 'pooled', 'rotated'):
        measured = membership.roll(1, dims=1) if mode == 'rotated' else membership
        mean, var = summaries(coords, measured, mode)
        moments[mode] = measured, mean, var

    def logits(i):
        """Apply shared coefficients and moments to just this person's query profiles."""
        a, b, initial, _ = parts[i]
        change = a[:, 128:]@common + b[:, 128:]@local[i]
        base = initial[:, 128:]+change.reshape_as(initial[:, 128:])
        z = net.visible(4*torch.cat((a[:, 128:], b[:, 128:]), dim=2)).tanh()
        values = {'disabled': base[0]}
        gap = error
        for mode, (measured, mean, var) in moments.items():
            own = measured[i:i+1]
            prob = posterior(z, own, mean[i:i+1], var[i:i+1], net.temperature.sigmoid())
            density = profiles(prob, own, labels[i:i+1])
            # Reconstruct the same histogram from a posterior over measured cells.
            weights = (prob/own.sum(1)[:, None])@own.transpose(1, 2)
            direct = weights@labels[i:i+1].flatten(2)
            gap = max(gap, float(abs(density.flatten(2)-direct).max()),
                      float(abs(weights.sum(-1)-1.).max()), float(abs(density.sum(-1)-1.).max()))
            offset = (16*density).clamp_min(1.e-6).log()
            values[mode] = (base+2*net.influence.sigmoid()*offset)[0]
        if not gap < 1.e-9 or not all(torch.isfinite(v).all() for v in values.values()):
            raise ArithmeticError('Unverified cohort fit or prototype posterior')
        return values, gap

    return logits


@torch.no_grad()
def forecast(models, x, y, queries):
    """Yield the six source histograms per person in their original query order."""
    n = len(y)
    if (len(models) != 2 or not n or x.shape != (n, 128, 5) or y.shape != (n, 128, 6)
            or len(queries) != n or any(not len(q) or q.shape[1:] != (5,) for q in queries)
            or any(not np.isfinite(a).all() or a.min() < 0 for a in (x, y, *queries))):
        raise ValueError('Require 128 paired examples and a nonempty five-marker query per person')
    panels = [torch.as_tensor(np.concatenate([a, q]), dtype=torch.float64)
              for a, q in zip(x, queries, strict=True)]
    paired = torch.as_tensor(y, dtype=torch.float64)
    first, second = [_prepare(net, panels, paired) for net in models]
    for i in range(n):
        a, left = first(i)
        b, right = second(i)
        values = [a['joint'] if k == 'first' else .5*(a[k]+b[k]) for k in MODES]
        yield torch.stack(values).softmax(-1).numpy(), max(left, right)


def fit_modes(original, y, replacement):
    """Replace G for each mode and learn on held 96-to-32 predictions only."""
    n = len(y)
    if (original.shape != (n, 4, 128, 6, 64) or y.shape != (n, 128, 6)
            or replacement.shape != (n, len(MODES), 128, 6, 64)):
        raise ValueError('Require aligned 541 and 545 held prediction blocks')
    work = original.copy()
    coefficients = {}
    gap = 0.
    for j, mode in enumerate(MODES):
        work[:, 0] = replacement[:, j]
        fitted, error = gate.fit(work, y)
        gap = max(gap, error)
        for key in ('scale', 'shared', 'marker', 'joint'):
            coefficients[mode+'_'+key] = fitted[key]
    return coefficients, gap


def predict(p, y, rtn, coef):
    """Restore eight query CDFs from rank-bin packets, paired counts and frozen R,T,N."""
    n = rtn.shape[1] if rtn.ndim == 4 else 0
    if (not n or rtn.shape != (3, n, 6, 64) or not gate.valid(rtn) or y.shape != (128, 6)
            or p.shape != (len(MODES), n, 6, 16) or not np.isfinite(p).all()
            or p.min() < 0. or np.max(abs(p.sum(-1)-1.)) > 1.e-10):
        raise ValueError('Invalid source histograms, reference counts or R,T,N curves')
    reference = torch.as_tensor(y)[None].expand(len(MODES), -1, -1)
    grid = cdf(torch.from_numpy(p), reference).numpy()
    estimates = {}
    gap = 0.
    for j, mode in enumerate(MODES):
        gap = max(gap, overlap_check(p[j], y, grid[j]))
        source = grid[j].clip(0, 1)
        curves = np.concatenate([source[None], rtn]).transpose(1, 2, 0, 3)
        uv = gate.coordinates(gate.distances(curves), coef[mode+'_scale'])
        membership = gate.memberships(uv, 'joint')
        weights = np.einsum('nmg,mgk->nmk', membership, coef[mode+'_joint'])
        if weights.min() < 0 or not np.max(abs(weights.sum(-1)-1)) < 1.e-11:
            raise ArithmeticError('Invalid transferred weights')
        estimates['prototype_'+mode] = np.einsum('nmk,nmkt->nmt', weights, curves)
        if mode == 'joint':
            estimates['prototype_source'] = source
            marker = coef['joint_marker'][:, 0]
            estimates['prototype_marker'] = np.einsum('mk,nmkt->nmt', marker, curves)
    values = np.stack([estimates[key] for key in METHODS])
    if not gate.valid(values):
        raise ArithmeticError('Invalid transferred distributions')
    return values.clip(0, 1), gap
