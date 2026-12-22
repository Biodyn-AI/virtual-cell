"""Separate between-donor variation from changes across a donor's tissue fragments."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from scripts.repeat_citrate_condensation import normalized


def representations(x, donors):
    """Encode donor means and deviations for the existing square-root regression."""
    if (x.shape != (len(donors),19) or donors.ndim != 1 or not len(x)
            or not (x.min() >= 0 and x.max() <= 1)):
        raise ValueError('Require 19 bounded coordinates per specimen and aligned donor keys')
    z = np.sqrt(x)
    mean = np.empty_like(z)
    shuffled = np.empty_like(z)
    rng = np.random.default_rng(326)
    for k in np.unique(donors):
        keep = donors == k
        mean[keep] = z[keep].mean(0)
        shuffled[keep] = rng.permutation(z[keep])
    # The existing estimator takes square roots and centers columns on training
    # donors. Adding one makes deviations nonnegative and cancels on centering.
    center = mean**2
    delta = (1.+(z-mean))**2
    separated = np.column_stack((center,delta))
    return dict(fragment_mean=center, fragment_delta=delta,
                fragment_plus_mean=np.column_stack((x,center)),
                fragment_unanchored=separated,
                fragment_shuffle=np.column_stack((center,(1.+(shuffled-mean))**2)),
                fragments=separated)


def regress(x, y, mass, donors, held, *, trees=128):
    """Use the same donor and labeled-mass weights for the three regression controls."""
    if (held.dtype != np.bool_ or held.shape != donors.shape or held.all() or not held.any()
            or np.intersect1d(donors[held],donors[~held]).size or mass.shape != donors.shape
            or x.shape[0] != len(donors) or y.shape != (len(donors),6)
            or mass.min() <= 0 or not np.isfinite(y[~held]).all()):
        raise ValueError('Require complete disjoint donors with positive measured heavy mass')
    _, code, count = np.unique(donors[~held],return_inverse=True,return_counts=True)
    wt = 1./(count[code]*len(count))
    z = np.sqrt(x)
    z -= wt @ z[~held]
    sd = np.sqrt(wt @ (z[~held]**2))
    z /= np.where(sd>1.e-12,sd,1.)
    wt *= mass[~held]
    wt /= wt.sum()
    options = dict(n_estimators=trees,min_samples_leaf=3,random_state=326,n_jobs=1)
    methods = dict(ridge=Ridge(2.),extra=ExtraTreesRegressor(**options),forest=RandomForestRegressor(**options))
    answers = {}
    for name,model in methods.items():
        model.fit(z[~held],y[~held],sample_weight=wt if name=='ridge' else len(wt)*wt)
        answers[name] = normalized(model.predict(z[held]).clip(min=0))
    return answers
