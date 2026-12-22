"""Study 839. Static copies of three frozen calculations admitting five indices.

The source-equivalence test allows only the respective index guards and the
qualified 828 module alias in outcomes, which avoids shadowing split below.
"""
import numpy as np

from scripts import systems_polysome_input as old
from scripts.systems_polysome_input import SCALES
from vhcell.systems_polysome_programs import (
    METHODS, Ridge, StandardScaler, _tree, programs, shuffle, transport,
)


# Study 829, scripts/systems_polysome_reliability.py
def split(inputs, held, q, bio):
    """Keep the other indices of test genes out of both scaling and fitting."""
    r, n, width = inputs.shape
    if (r not in (2, 3, 5) or width != 3 or held.shape != (n,) or held.dtype != bool
            or bio.shape != (n, 8) or q not in old.SCALES or np.min(inputs) < 0
            or not np.isfinite(inputs).all() or not (0 < held.sum() < n)):
        raise ValueError('Bad packet or partition')
    # One median per visible library and rotation, estimated on other chromosomes.
    scales = old.split._scale(inputs[:, ~held].transpose(1, 0, 2))
    levels = np.log2(1 + inputs / (q * scales[:, None]))
    control, poly, exposed = np.moveaxis(levels, -1, 0)
    d = exposed - control
    x = np.concatenate((levels, d[..., None], (control - poly)[..., None], inputs > 0,
                        np.broadcast_to(bio, (r, n, 8))), axis=2)
    u = np.stack([d[np.arange(r) != k][:, ~held].mean(0) for k in range(r)])
    return x[:, ~held].reshape(-1, 16), u.ravel(), x[:, held]


# Study 830, src/vhcell/systems_polysome_programs.py
def fold(visible, groups, outer, q, bio, priors):
    r, n, width = visible.shape
    if (r not in (2, 3, 5) or width != 3 or groups.shape != (n,) or set(groups) != set(range(4))
            or outer not in range(4) or bio.shape != (n, 8) or len(priors) != 5
            or any(layer.shape[0] != n for layer in priors) or q not in (.1, 1.)
            or not np.isfinite(visible).all() or visible.min() < 0):
        raise ValueError('Invalid visible assay or prior dimensions')
    held = groups == outer
    values = visible.transpose(1, 0, 2)
    train = values[~held]
    if not (train > 0).any(0).all():
        raise ValueError('Missing positive library counts')
    scale = np.nanmedian(np.where(train > 0, train, np.nan), axis=0)
    levels = np.log2(1 + values / (q * scale))
    t, p, exposed = np.moveaxis(levels, -1, 0)
    d = exposed - t
    observed = d[~held]
    index = np.arange(r)
    target = np.column_stack([observed[:, index != k].mean(1) for k in index])
    norm = (observed**2).sum(0)
    slope = (observed * target).sum(0) / np.maximum(norm, 1.e-10)
    base = d * slope
    y = (target - base[~held]).ravel()
    query = base[held].ravel()
    features = np.concatenate((levels, values > 0, d[..., None], (t - p)[..., None],
                               np.broadcast_to(bio[:, None, :], (n, r, 8)),
                               np.broadcast_to(np.eye(r), (n, r, r))), axis=2)
    context = programs(d, groups, outer, priors)

    def inputs(extra):
        expanded = np.concatenate((features, extra), axis=2)
        return tuple(expanded[mask].reshape(-1, expanded.shape[-1]) for mask in (~held, held))

    def estimate(extra):
        x, z = inputs(extra)
        scaler = StandardScaler().fit(x)
        ridge = Ridge(alpha=200.).fit(scaler.transform(x), y).predict(scaler.transform(z))
        return np.column_stack((ridge, _tree(x, y, z, 'reg:squarederror'),
                                _tree(x, y, z, 'reg:absoluteerror'))) + query[:, None]

    def correct(pred):
        return transport(t[held].ravel(), p[held].ravel(), pred)

    def ablate(extra):
        raw = estimate(extra) @ weights
        return .5 * (raw + correct(raw))

    weights = np.array([.25, .375, .375])
    separate = estimate(context)
    raw = separate @ weights
    moved = correct(raw)
    x, z = inputs(context)
    direct = _tree(x, target.ravel(), z, 'reg:absoluteerror')
    permuted = programs(d, groups, outer, shuffle(priors, groups))
    return np.column_stack((.5 * (raw + moved), raw, moved, separate,
                            ablate(context[:, :, :0]), ablate(context[:, :, 6:]),
                            ablate(context[:, :, :6]), ablate(permuted),
                            direct, query)).reshape(held.sum(), r, len(METHODS))


# Study 828, scripts/systems_polysome_input.py
def outcomes(raw, groups, q):
    """Only historical training and scoring may use this function."""
    if (raw.ndim != 4 or raw.shape[:3] != (len(groups), 2, 2)
            or raw.shape[-1] not in (2, 3, 4, 5) or set(groups) != set(range(4))
            or q not in SCALES or not np.isfinite(raw).all() or raw.min() < 0):
        raise ValueError('Invalid scoring libraries')
    target = np.empty((len(raw), raw.shape[-1], 2))
    reference = np.empty_like(target)
    for k in range(4):
        test = groups == k
        scale = old.split._scale(raw[~test])
        labels, ref = old.split._target(raw[test], scale, q)
        target[test] = np.stack((labels['poly'], labels['y']), axis=-1)
        p = np.log2(1 + raw[test, :, 1] / (q * scale[:, 1]))
        reference[test] = np.stack((p[:, 1] - p[:, 0], ref), axis=-1)
    return target, reference
