"""Express the equal average of a pooled and a neural forecast in one weight table."""
import numpy as np


def combine(methods, pooled, neural_methods, neural):
    """Align the columns by method, retaining separate neural weights at each dose."""
    for names, weights in ((methods, pooled), (neural_methods, neural)):
        if (len(set(names)) != len(names) or weights.shape != (8, len(names))
                or not np.isfinite(weights).all() or np.any(weights < 0)
                or not np.allclose(weights.sum(1), 1., atol=1e-10, rtol=0.)):
            raise ValueError('Require unique method names and eight rows of convex weights')
    if not np.all(pooled == pooled[0]) or not set(neural_methods).issubset(methods):
        raise ValueError('The shared mixture must cover all neural methods at fixed weights')
    weights = .5*pooled
    weights[:, [methods.index(k) for k in neural_methods]] += .5*neural
    return weights
