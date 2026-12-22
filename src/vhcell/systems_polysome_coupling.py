"""Cross-index correction for discrepancies between control RNA fractions."""
import numpy as np

from vhcell import systems_polysome_programs as programs


NOMINEE = 'coupled_count'
METHODS = [NOMINEE, 'coupling_off', 'coupling_one', 'coupled_raw', 'coupled_no_programs',
           'within_index']


def coefficient(d, gap, within=False):
    """Estimate a bounded projection coefficient using different replicate indices."""
    if (d.ndim != 2 or d.shape != gap.shape or d.shape[1] < 2 or not len(d)
            or not np.isfinite(d).all() or not np.isfinite(gap).all()):
        raise ValueError('Expected paired measurements at multiple indices')

    def center(x):
        z = x - np.median(x, axis=0)
        bound = 5 * np.maximum(.05, np.median(np.abs(z), axis=0))
        z = np.clip(z, -bound, bound)
        return z - z.mean(0)

    g = center(gap)
    cov = g.T @ center(d)
    var = g.T @ g
    selection = np.eye(g.shape[1], dtype=bool)
    scale = var[selection].mean()
    if scale == 0:
        return 0.
    if not within:
        selection = ~selection
    denominator = max(0., var[selection].mean()) + .05 * scale
    return float(np.clip(-cov[selection].mean()/denominator, 0., 1.))


def _rates(d, gap):
    return {'off': 0., 'one': 1., 'cross': coefficient(d, gap),
            'within': coefficient(d, gap, within=True)}


def context(d, gap, groups, outer, priors):
    """Linearity lets all four projections reuse the same matrix factorizations."""
    r = d.shape[1]
    result = {k: np.empty((*d.shape, 2 * len(priors))) for k in ('off','one','cross','within')}
    for k in range(4):
        held = groups == k
        fit = (groups != outer) & ~held
        rates = _rates(d[fit], gap[fit])
        centered = gap - np.median(gap[fit], axis=0)
        components = np.column_stack((d.mean(1), d, centered.mean(1), centered))
        for j, prior in enumerate(priors):
            signals = programs.project(prior, fit, held, components)
            for name, beta in rates.items():
                predicted = signals[:, :r+1] + beta * signals[:, r+1:]
                result[name][held, :, 2*j] = predicted[:, :1]
                result[name][held, :, 2*j+1] = predicted[:, 1:]
    return result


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
    d, gap = exposed - t, t - p
    observed = d[~held]
    rates = _rates(observed, gap[~held])
    centered = gap[~held] - np.median(gap[~held], axis=0)
    common = np.concatenate((levels, values > 0, d[..., None], gap[..., None],
                             np.broadcast_to(bio[:, None, :], (n, r, 8)),
                             np.broadcast_to(np.eye(r), (n, r, r))), axis=2)
    projected = context(d, gap, groups, outer, priors)

    def estimate(key, include=True):
        proxy = observed + rates[key] * centered
        y = np.column_stack([proxy[:, np.arange(r) != k].mean(1) for k in range(r)])
        slope = (observed * y).sum(0) / np.maximum((observed**2).sum(0), 1.e-10)
        residual = (y - slope * observed).ravel()
        design = np.concatenate((common, projected[key]), axis=2) if include else common
        x, z = (design[mask].reshape(-1, design.shape[-1]) for mask in (~held, held))
        offset = (slope * d[held]).ravel()
        pred = offset + .5 * (programs._tree(x, residual, z, 'reg:squarederror').astype(float)
                              + programs._tree(x, residual, z, 'reg:absoluteerror'))
        return pred.reshape(-1, r)

    def move(y):
        return programs.transport(t[held], p[held], y)

    base = estimate('cross')
    return np.stack((move(base), move(estimate('off')), move(estimate('one')), base,
                     move(estimate('cross', False)), move(estimate('within'))), axis=2), rates
