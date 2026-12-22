"""Estimate a masked middle combination reading from four measured flanks."""
import numpy as np
from scipy.interpolate import Akima1DInterpolator, CubicSpline, PchipInterpolator
from scipy.optimize import isotonic_regression, least_squares
from scipy.special import expit, ndtri
from scipy.stats import qmc


T = np.array([-2., -1., 1., 2.])
SCALE = np.array([2., 5., 10., 20.])
PRIOR = np.outer([.45, .45, .10], [.20, .40, .30, .10]).ravel()


def templates(power):
    """Single- and two-sigmoid curves plus a flat response."""
    grid = np.arange(-2, 3)
    u = qmc.Sobol(8, scramble=True, seed=357).random_base2(power).T[:, :, None]
    top = (100 + 5*ndtri(u[0])).clip(80, 120)
    low = top*u[1]**3
    def fraction(i):
        return expit((8*u[i]-4-grid)*.3*(5/.3)**u[i+1])
    first = fraction(2)
    return np.stack((low+(top-low)*first, low+(top-low)*first*fraction(4),
                     np.broadcast_to(top, first.shape)))


def cdf4(x):
    v = x / np.sqrt(4+x*x)
    return .5+v*(.75-.25*v*v)


def update(evidence, prior):
    weights = prior.copy()
    for _ in range(12):
        posterior = evidence * weights
        mass = posterior / posterior.sum(axis=1, keepdims=True)
        weights = (mass.sum(0)+24*prior)/(len(evidence)+24)
    return weights


def _likelihood(row, curves, scale):
    # The common density constant cancels but the scale factor does not.
    likelihood = scale**-4.
    for value, j in zip(row, (0, 1, 3, 4), strict=True):
        likelihood = likelihood * (1 + ((value-curves[:, j])/(2*scale))**2)**-2.5
    return likelihood


def _summarize(mass, center, scale):
    mass = mass / mass.sum()
    lo, hi = center.min(), center.max()
    for _ in range(40):
        mid = (lo+hi)*.5
        if mass @ cdf4((mid-center)/scale) < .5:
            lo = mid
        else:
            hi = mid
    median = (lo+hi)*.5
    if abs(mass @ cdf4((median-center)/scale)-.5) > 1e-10:
        raise ArithmeticError('Predictive median failed to converge')
    return mass @ center, median


def predictive(x, curves, scale, prior):
    """Conditional mean and median for a fixed discrete posterior model."""
    return np.array([_summarize(prior*_likelihood(row, curves, scale), curves[:, 2], scale)
                     for row in x]).T


def bayes(x, power=13):
    """Estimate noise and curve-family frequencies using just the visible screen."""
    if x.ndim != 2 or x.shape[1] != 4 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Require a full four-flank screen')
    bank = templates(power)
    curves = np.repeat(bank, len(SCALE), axis=0).reshape(-1, 5)
    scale = np.repeat(np.tile(SCALE, len(bank)), bank.shape[1])
    evidence = np.stack([_likelihood(row, curves, scale).reshape(12, -1).mean(1) for row in x])
    priors = {'fixed_prior': PRIOR}
    for key, keep in [('single_hill', np.arange(12)<4), ('product_hill', np.arange(12)//4 == 1),
                      ('noise_five', np.arange(12)%4 == 1), ('diagonal_response', np.ones(12, bool))]:
        prior = PRIOR*keep
        priors[key] = update(evidence, prior/prior.sum())
    values = {k: np.empty(len(x)) for k in [*priors, 'posterior_mean']}
    for i, row in enumerate(x):
        likelihood = _likelihood(row, curves, scale)
        for key, proportions in priors.items():
            prior = np.repeat(proportions, bank.shape[1])
            keep = prior > 0
            mean, median = _summarize(prior[keep]*likelihood[keep], curves[keep, 2], scale[keep])
            values[key][i] = median
            if key == 'diagonal_response':
                values['posterior_mean'][i] = mean
    return values, priors


def _hill(x):
    def residual(theta):
        intercept, slope = theta
        return 100*expit(intercept-slope*T)-x
    def jacobian(theta):
        p = expit(theta[0]-theta[1]*T)
        gradient = 100*p*(1-p)
        return np.column_stack((gradient, -T*gradient))
    # Nearly saturated readings can take many steps along a flat objective.
    fit = least_squares(residual, x0=[0., 1.], bounds=([-30., 0.], [30., 15.]),
                        jac=jacobian, max_nfev=5000,
                        xtol=1.e-11, ftol=1.e-11, gtol=1.e-11)
    if not fit.success:
        raise ArithmeticError(fit.message)
    return 100*expit(fit.x[0])


def interpolate(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 4 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Require measured flanks in increasing dose order')
    iso = np.array([isotonic_regression(row, increasing=False).x for row in x])
    return dict(midpoint=x[:, 1:3].mean(1), four_mean=x.mean(1), central_mean=np.median(x, axis=1),
                cubic=CubicSpline(T, x, axis=1)(0.), natural=CubicSpline(T, x, axis=1, bc_type='natural')(0.),
                pchip=PchipInterpolator(T, x, axis=1)(0.), akima=Akima1DInterpolator(T, x, axis=1)(0.),
                isotonic=iso[:, 1:3].mean(1), quadratic=np.polyfit(T, x.T, 2)[2],
                hill=np.array([_hill(row) for row in x]), inner_low=x[:, 1], inner_high=x[:, 2])


def learned(x, y, q):
    """Fit the same direct and interpolation-residual controls on pooled calibration rows."""
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neighbors import KNeighborsRegressor

    forests = dict(n_estimators=256, min_samples_leaf=4, max_features=1., n_jobs=1, random_state=357)
    boost = dict(n_estimators=100, learning_rate=.05, max_depth=3, min_samples_leaf=4, random_state=357)
    models = dict(ridge=Ridge(alpha=100.), neighbors=KNeighborsRegressor(n_neighbors=20),
                  extra=ExtraTreesRegressor(**forests), forest=RandomForestRegressor(**forests),
                  boost=GradientBoostingRegressor(loss='squared_error', **boost),
                  absolute=GradientBoostingRegressor(loss='absolute_error', **boost))
    estimates = {}
    for key, model in models.items():
        estimates[key+'_raw'] = model.fit(x, y).predict(q)
        residual = y-x[:, 1:3].mean(1)
        estimates[key+'_residual'] = q[:, 1:3].mean(1) + model.fit(x, residual).predict(q)
    return estimates
