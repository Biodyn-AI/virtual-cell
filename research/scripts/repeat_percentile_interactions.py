"""Let rank combinations depend on the predicted levels and disagreement for each cell."""
import numpy as np


# Frozen order of the 84 methods in study 250. Study 252 used these 39 inputs.
SELECTED = np.r_[37:48, 51:68, 69:78, 81, 82]


def design(p):
    """Interaction terms have zero mean within each marker and use no target values."""
    if (p.ndim != 3 or p.shape[0] != 84 or p.shape[1] < 2 or p.shape[2] != 6
            or not (p.min() >= 0 and p.max() <= 1)):
        raise ValueError('Require a full bank of six-marker forecasts in study 250 order')
    raw = p[SELECTED].transpose(1, 2, 0)
    # Use count-based ranks as the reference for measuring disagreement.
    level = 4*(p[62]-.5)
    delta = raw - p[62, :, :, None]
    gap = 4*(p[58]-p[64])
    spread = level.std(1, keepdims=True)
    extra = np.concatenate([delta * x[..., None] for x in (level, abs(level), gap, spread)], axis=2)
    extra -= extra.mean(0)
    return np.concatenate([raw, extra], axis=2).reshape(-1, 5*len(SELECTED))


def products(p, y):
    """One historical person's normal equations with a sum-to-one base forecast."""
    x = design(p)
    if y.shape != p.shape[1:] or not (y.min() >= 0 and y.max() <= 1):
        raise ValueError('Require aligned measured midpercentiles')
    x[:, :len(SELECTED)] -= y.reshape(-1, 1)
    return x.T @ x / len(x)


def fit(gram, *, penalty=1.e-4, interactions=True):
    """Ridge on both blocks. Only the base coefficients must sum to one."""
    n = len(SELECTED)
    if gram.shape != (5*n, 5*n) or not np.isfinite(gram).all() or not (0 < penalty < np.inf):
        raise ValueError('Expected finite residual products and a positive penalty')
    size = 5*n if interactions else n
    ridge = np.r_[np.full(n, 1.e-6), np.full(size-n, penalty)]
    constraint = np.r_[np.ones(n), np.zeros(size-n)]
    solution = np.linalg.solve(gram[:size, :size]+np.diag(ridge), constraint)
    return np.pad(solution/solution[:n].sum(), (0, 5*n-size))


def predict(p, coef):
    """Apply one externally fitted model to one participant."""
    return (design(p) @ coef).reshape(p.shape[1:]).clip(0, 1)
