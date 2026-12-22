"""Find the best attainable worst-laboratory MAE for a single convex forecast mixture."""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def fit_shared_weights(forecasts, outcomes, laboratories):
    """Minimize each laboratory's worst proportional regret against its best supplied forecast.

    This is an outcome-informed bound on training data. A separately held panel
    is necessary to estimate the generalization of the weights it returns.
    """
    predictions=np.asarray(forecasts,dtype=float)
    observed,sites=np.asarray(outcomes,dtype=float),np.asarray(laboratories)
    if (predictions.ndim!=2 or min(predictions.shape)<1 or observed.shape!=(len(predictions),)
            or sites.shape!=observed.shape or not np.isfinite(predictions).all() or not np.isfinite(observed).all()):
        raise ValueError('Expected finite aligned forecasts, observations and laboratory IDs')
    ids,groups=np.unique(sites,return_inverse=True)
    # Scale each assay to its own best method. This gives both laboratories equal influence.
    scale=np.array([np.abs(predictions[groups==i]-observed[groups==i,None]).mean(0).min() for i in range(len(ids))])
    if np.any(scale<=0):
        raise ValueError('Relative regret requires a positive reference error at each laboratory')
    residual=(predictions-observed[:,None])/scale[groups,None]
    n,methods=residual.shape
    identity=sparse.eye(n,format='csr')
    zero=sparse.csr_matrix((n,1))
    absolute=sparse.vstack((sparse.hstack((residual,-identity,zero)),sparse.hstack((-residual,-identity,zero))))
    counts=np.bincount(groups)
    means=sparse.coo_matrix((1/counts[groups],(groups,np.arange(n))),shape=(len(ids),n))
    limits=sparse.hstack((sparse.csr_matrix((len(ids),methods)),means,-np.ones((len(ids),1))))
    objective=np.r_[np.zeros(methods+n),1.]
    solution=linprog(objective,A_ub=sparse.vstack((absolute,limits),format='csr'),b_ub=np.r_[np.zeros(2*n),np.ones(len(ids))],
                     A_eq=sparse.csr_matrix(np.r_[np.ones(methods),np.zeros(n+1)][None,:]),b_eq=[1.],
                     bounds=[(0.,1.)]*methods+[(0.,None)]*n+[(None,None)],method='highs')
    if not solution.success:
        raise RuntimeError(f'Could not verify the convex forecast bound: {solution.message}')
    weights=solution.x[:methods]
    achieved=max(np.mean(abs(residual[groups==i]@weights))-1. for i in range(len(ids)))
    if abs(achieved-solution.fun)>1e-7 or abs(weights.sum()-1)>1e-8 or weights.min() < -1e-8:
        raise RuntimeError('The fitted weights do not attain the reported shared objective')
    return weights,float(achieved)
