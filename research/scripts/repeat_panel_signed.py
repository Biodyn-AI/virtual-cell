"""Learn signed differences between probabilistic predictors on other cohorts."""
import numpy as np

from scripts.repeat_surface_fusion import project

METHODS = ('signed_convex','signed_marker','signed_common','signed_strong',
           'signed_equal','signed_earlier','signed398')


def select(names):
    if (len(names)!=len(set(names)) or len(names)<51 or 'population' not in names[:-50]
            or names[-50]!='pit_raw' or names[-7]!='panel_forest' or names[-1]!='matched387'
            or 'forest_penalized' not in names[-50:]):
        raise ValueError('Require one population and the 50 shared reference estimates')
    return [names.index('population'),*range(len(names)-50,len(names))]


def simplex(gram, anchor):
    """Minimize a strictly convex quadratic on the simplex by changing active faces."""
    w = np.eye(len(gram))[anchor]
    active = [anchor]
    for _ in range(10*len(w)):
        h = gram[np.ix_(active,active)]
        # Work with differences to the last active point. This eliminates the
        # equality constraint even when a constant loss makes the Gram singular.
        trial = np.zeros_like(w)
        if len(active)>1:
            delta = h[:-1,:-1]-h[:-1,[-1]]-h[[-1],:-1]+h[-1,-1]
            trial[active[:-1]] = np.linalg.solve(delta,h[-1,-1]-h[:-1,-1])
        trial[active[-1]] = 1.-trial.sum()
        negative = trial<0.
        if negative.any():
            step = np.min(w[negative]/(w[negative]-trial[negative]))
            w = (w+step*(trial-w)).clip(0.)
            active = [k for k in active if w[k]>1.e-13]
            continue
        w = trial
        gradient = gram@w
        entry = int(gradient.argmin())
        if w@gradient-gradient[entry]<1.e-13:
            return w
        if entry in active:
            raise ArithmeticError('Nonstationary face')
        active.append(entry)
    raise ArithmeticError('Nonnegative comparison did not converge')


def coefficients(gram, anchor, *, penalty=.025, equal=False, nonnegative=False):
    """Optimize integrated loss, charging only changes from the baseline."""
    ids = np.delete(np.arange(len(gram)),anchor)
    cross = gram[np.ix_(ids,ids)]-gram[ids,anchor,None]-gram[anchor,ids]+gram[anchor,anchor]
    target = gram[anchor,anchor]-gram[ids,anchor]
    scale = np.maximum(1.e-6,np.diag(cross))
    if equal:
        scale = np.full_like(scale,scale.mean())
    if nonnegative:
        system = gram.copy()
        system[ids,ids] += penalty*scale
        return simplex(system,anchor)
    w = np.zeros(len(gram))
    w[ids] = np.linalg.solve(cross+penalty*np.diag(scale),target)
    w[anchor] = 1.-w.sum()
    return w


def fit(grams, names, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown study')
    g = np.mean([v for k,v in grams.items() if k!=exclude],axis=0)
    if g.shape!=(7,51,51) or not np.isfinite(g).all() or len(names)!=51:
        raise ValueError('Require complete training statistics')
    anchor = names.index('forest_penalized')
    shared = g.mean(0)
    common = coefficients(shared,anchor)
    weights = []
    for local in g:
        blended = .75*local+.25*shared
        weights.append([coefficients(blended,anchor,nonnegative=True),coefficients(local,anchor),
                        common,coefficients(blended,anchor,penalty=.25),coefficients(blended,anchor,equal=True),
                        np.pad(coefficients(blended[:-6,:-6],anchor),(0,6)),coefficients(blended,anchor)])
    return np.array(weights)


def update(weights, cdf):
    """Return both the valid distributions and their pre-projection estimates."""
    if (cdf.ndim!=3 or cdf.shape[2]!=64 or weights.shape[1]!=len(cdf)
            or not np.allclose(weights.sum(1),1.,atol=1.e-12,rtol=0.)):
        raise ValueError('Require one affine combination per predictor')
    raw = (weights@cdf.reshape(len(cdf),-1)).reshape(len(weights),*cdf.shape[1:])
    return project(raw),raw
