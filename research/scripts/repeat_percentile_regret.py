"""Learn a common rank estimator by minimizing worst historical excess error."""
import numpy as np
from scipy.optimize import minimize


def optimize(gram, baseline, *, keep=None, uniform=False):
    """Solve the small dual over studies. Certify the result against the primal bound."""
    n = len(gram)
    if (n < 2 or gram.shape != (n, len(baseline), len(baseline)) or not np.isfinite(gram).all()
            or not np.isfinite(baseline).all() or abs(baseline.sum()-1.) > 1.e-10):
        raise ValueError('Require finite squared-error matrices and a common baseline')
    target = baseline @ gram @ baseline
    if keep is None:
        keep = np.arange(len(baseline))
    g = gram[:, keep][:, :, keep]
    penalty = 1.e-6*np.eye(len(keep))

    def solve(mass):
        cost = np.tensordot(mass, g, axes=1)+penalty
        direction = np.linalg.solve(cost, np.ones(len(keep)))
        w = direction / direction.sum()
        return w, w @ g @ w - target

    # Envelope theorem. The derivative of the optimal weighted loss is
    # the vector of excess losses evaluated at its own minimizing coefficients.
    initial = np.full(n, 1/n)
    _, pilot = solve(initial)
    scale = max(1.e-5, np.max(np.abs(pilot)))

    def dual(mass):
        w, regret = solve(mass)
        return -(mass @ regret + w @ penalty @ w)/scale, -regret/scale

    mass = initial
    if not uniform:
        solution = minimize(dual, initial, method='SLSQP', jac=True, bounds=[(0., 1.)]*n,
                            constraints={'type': 'eq', 'fun': lambda v: v.sum()-1.,
                                         'jac': lambda v: np.ones_like(v)},
                            options={'ftol': 1.e-14, 'maxiter': 500})
        mass = solution.x.clip(0., 1.)
        mass /= mass.sum()
    w, regret = solve(mass)
    gap = None if uniform else float(regret.max()-mass @ regret)
    if not np.isfinite(w).all() or (gap is not None and not -1.e-12 <= gap <= 1.e-9):
        raise ArithmeticError('Uncertified study-weight optimum')
    out = np.zeros_like(baseline, dtype=float)
    out[keep] = w
    return out, mass, gap


def fit(history, receiving):
    """Exclude the receiving study before inspecting any training matrix."""
    if receiving not in history:
        raise ValueError('Specify a study to exclude')
    gram = np.stack([v for k, v in history.items() if k != receiving])
    if gram.shape[1:] != (61, 61):
        raise ValueError('Expected the 61 isolated reference and historical estimates')
    # The last columns are the joint correction and the two updated networks.
    baseline = np.r_[np.zeros(58), .5, .25, .25]
    return dict(regret_mean=optimize(gram, baseline, uniform=True),
                regret_no_update=optimize(gram, baseline, keep=np.arange(59)),
                regret_recent=optimize(gram, baseline, keep=np.arange(40, 61)),
                regret=optimize(gram, baseline))
