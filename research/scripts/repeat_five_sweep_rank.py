"""Infer expected ranks from ordered threshold probabilities and a rank density."""
import numpy as np
from scripts.repeat_five_reconcile import allocate


def category_masses(probabilities, cuts):
    """Project onto decreasing probabilities, constraining ties to agree."""
    p = np.asarray(probabilities, dtype=float)
    if (p.ndim != 2 or not p.size or cuts.shape != (p.shape[1],)
            or not np.isfinite(cuts).all() or np.any(cuts[:-1] > cuts[1:])
            or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1):
        raise ValueError('Require ordered thresholds and valid exceedance probabilities')
    _, starts, weights = np.unique(cuts, return_index=True, return_counts=True)
    total = np.add.reduceat(p, starts, axis=1)
    # Weighted interval means give the exact least-squares isotonic fit. Each
    # interval starts and ends at a distinct threshold, keeping tied cuts together.
    n = len(weights)
    cumulative = np.pad(total.cumsum(1), ((0, 0), (1, 0)))
    counts = np.r_[0, weights.cumsum()]
    fitted = np.empty_like(total)
    for i in range(n):
        sums = cumulative[:, None, i+1:] - cumulative[:, :i+1, None]
        sizes = counts[None, i+1:] - counts[:i+1, None]
        fitted[:, i] = (sums / sizes).max(2).min(1)
    # Independently check the optimality equations. Cumulative residuals are
    # nonnegative and must vanish wherever neighboring fitted values differ.
    residual = (fitted * weights - total).cumsum(1)
    drops = -np.diff(fitted, axis=1)
    error = max(-residual.min(), abs(residual[:, -1]).max(),
                -drops.min(initial=0), abs(residual[:, :-1] * drops).max(initial=0))
    if error > 1.e-11:
        raise ArithmeticError('Unverified monotone projection')
    ordered = np.minimum.accumulate(fitted.clip(0., 1.), axis=1)
    return -np.diff(ordered, axis=1, prepend=1., append=0.), float(error)


def ranks_from_levels(density, probabilities, cuts):
    """Return ranks with the supplied density and with a uniform density."""
    if (probabilities.ndim != 3 or probabilities.shape[1] != 6
            or density.shape != (len(probabilities), 6, 16) or not len(density)
            or cuts.shape != probabilities.shape[1:] or not np.isfinite(density).all()
            or density.min() <= 0 or abs(density.sum(2) - 1).max() > 1.e-10):
        raise ValueError('Incompatible rank density and thresholds')
    ranks = np.zeros(density.shape[:2])
    simple = np.zeros_like(ranks)
    checks = dict(mass=0., log_contrast=0., steps=0, optimality=0., uniform=0.)
    edges = np.arange(17) / 16.
    for j in range(6):
        masses, error = category_masses(probabilities[:, j], cuts[j])
        checks['optimality'] = max(checks['optimality'], error)
        bounds = np.r_[0., masses.mean(0).cumsum()].clip(0., 1.)
        bounds[-1] = 1.
        simple[:, j] = masses @ ((bounds[:-1] + bounds[1:]) / 2)
        for k, (left, right) in enumerate(zip(bounds[:-1], bounds[1:])):
            pieces = edges.clip(left, right)
            lengths = np.diff(pieces)
            values, info = allocate(density[:, j], masses[:, k], lengths)
            mid = (pieces[:-1] + pieces[1:]) / 2
            ranks[:, j] += values @ mid
            # A uniform reference has the same conditional mean for every cell.
            gap = abs(lengths @ mid - (right**2 - left**2) / 2)
            checks['uniform'] = max(checks['uniform'], float(gap))
            for name, value in info.items():
                checks[name] = max(checks[name], value)
    checks['rank_mean'] = float(max(abs(z.mean(0) - .5).max() for z in (simple, ranks)))
    if checks['rank_mean'] > 1.e-10 or checks['uniform'] > 1.e-12 or checks['mass'] > 1.e-11:
        raise ArithmeticError('Unverified rank allocation')
    return ranks, simple, checks
