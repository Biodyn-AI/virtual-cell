"""Learn distinct combinations for specimen-level and within-person CDF prediction."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from scripts.repeat_adaptive_panel import objective
from scripts.repeat_surface_fusion import project
from scripts.repeat_surface_score import WIDTHS, GRID


def features(x, y, query, cdf):
    """Use one row per protein. No hidden target is needed to evaluate any column."""
    if (x.shape != (16, 7) or y.shape != (16, 6) or query.shape != (len(query), 7)
            or cdf.shape != (11, len(query), 6, 64)):
        raise ValueError('Different panel, query or expert dimensions')
    if any(v.dtype.kind not in 'ui' or v.min() < 0 for v in (x, y, query)):
        raise ValueError('Require integer counts')
    if not (cdf.min() >= 0 and cdf.max() <= 1 and np.diff(cdf).min() >= -1e-5):
        raise ValueError('Invalid expert distributions')
    visible = np.vstack([x, query]).astype(float)
    log = np.log1p(visible)
    zeros = (visible == 0).mean(0)
    paired = np.log1p(y.astype(float))
    z = (log - log.mean(0)) / log.std(0).clip(.23)
    target = (paired - paired.mean(0)) / paired.std(0).clip(.25)
    association = (z[:16].T @ target) / 16
    # Compare joint forecasts to local regression and trees at both scales.
    prior, local = cdf[:2].mean(0, dtype=float), cdf[8:10].mean(0, dtype=float)
    delta = (prior - local) @ WIDTHS
    ref = (y[..., None] <= GRID[:-1]).mean(0)
    variation = (prior @ WIDTHS).std(0)
    cols = [
        1., *np.eye(6), (zeros.mean() - .2) * 4, zeros.max() * 2 - 1, zeros[2], zeros[3],
        log.mean() - 2, np.abs(z[:16].mean(0)).max(), (y == 0).mean(0) - .5,
        paired.std(0) - .75, paired.mean(0) - log.mean(), association[0], association[3],
        np.max(np.abs(association), axis=0), delta.mean(0), delta.std(0), variation,
        ((prior.mean(0) - ref) ** 2) @ WIDTHS
    ]
    return np.clip(np.stack(np.broadcast_arrays(*cols), axis=1), -3, 3)


def moments(cdf, outcome):
    """Two quadratic losses per marker. Their sum recovers ordinary distribution loss."""
    if outcome.shape != cdf.shape[1:3]:
        raise ValueError('Mismatched targets')
    error = np.subtract(cdf, outcome[..., None] <= GRID[:-1], dtype=float)
    error *= np.sqrt(WIDTHS)
    avg = error.mean(1, keepdims=True)

    def gram(values):
        rows = values.transpose(2, 0, 1, 3).reshape(values.shape[2], len(values), -1)
        return (rows @ rows.swapaxes(-1, -2)) / values.shape[1]

    return np.stack((gram(avg), gram(error - avg)))


def train(z, grams, mass):
    """Fit on full training participants with equal total weight per historical laboratory."""
    count = grams.shape[-1]
    if (grams.shape != (len(z), 2, 6, count, count) or z.shape[1] != 6
            or mass.shape != (len(z),) or mass.min() <= 0 or not np.isclose(mass.sum(), 1)):
        raise ValueError('Invalid specimen weights or losses')
    weight = np.repeat(mass / 6, 6)

    def fit(width, target):
        design = np.ascontiguousarray(z[:, :, :width].reshape(-1, width))
        opt = minimize(objective, np.zeros(width * count),
                       args=(design, target.reshape(-1, count, count), weight),
                       method='L-BFGS-B', jac=True,
                       options={'ftol': 1e-11, 'gtol': 1e-8, 'maxiter': 2000})
        if not opt.success:
            raise ArithmeticError(opt.message)
        return opt.x.reshape(width, count).tolist()

    def split(width):
        return [fit(width, grams[:, index]) for index in (0, 1)]

    total = grams.sum(1)
    return dict(fixed=[fit(1, total)], fixed_split=split(1),
                shared=[fit(z.shape[-1], total)], split=split(z.shape[-1]))


def weights(z, coef):
    coef = np.asarray(coef)
    if (coef.ndim != 3 or len(coef) not in (1, 2) or not np.isfinite(coef).all()
            or coef.shape[1] not in (1, z.shape[1])):
        raise ValueError('Invalid component coefficients')
    return softmax(z[:, :coef.shape[1]] @ coef, axis=-1)


def merge(cdf, mix, *, enforce=True):
    """Project the sum back to a valid distribution in the grid-weighted norm."""
    if mix.shape not in ((1, 6, len(cdf)), (2, 6, len(cdf))):
        raise ValueError('Different mixture or protein dimensions')
    estimate = np.einsum('mi,inmg->nmg', mix[-1], cdf)
    if len(mix) == 2:
        # Keep the second model's cell differences and replace only its mean.
        estimate += np.einsum('mi,img->mg', mix[0] - mix[1], cdf.mean(1, dtype=float))
    return project(estimate).astype('float32') if enforce else estimate


def predict(sample, bank, fit_record):
    from scripts.repeat_split_experts import EXPERTS
    if fit_record['methods'] != list(EXPERTS):
        raise ValueError('Different expert order')
    cdf = np.stack([bank[k] for k in EXPERTS])
    z = features(sample['x'], sample['y'], sample['query'], cdf)
    return {name: merge(cdf, weights(z, coef)) for name, coef in fit_record['fits'].items()}
