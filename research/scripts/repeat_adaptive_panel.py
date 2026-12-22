"""Choose a convex combination for each cell and target, using only the paired reference and visible counts."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from scripts.repeat_surface_score import GRID, WIDTHS

EXPERTS = ('sparse','observed','kumo','tabdpt','forest_shared_8')
COLUMNS = {'fixed':1,'common':7,'sparsity':8,'adaptive':None}


def features(x,y,query,cdf):
    """The first eight columns give nested controls. Later columns measure local extrapolation."""
    if (x.shape!=(128,7) or y.shape!=(128,6) or query.shape!=(len(query),7)
            or cdf.shape!=(len(EXPERTS),len(query),6,len(WIDTHS))):
        raise ValueError('Different reference size, markers or forecasts')
    if any(v.dtype.kind not in 'ui' or v.min()<0 for v in (x,y,query)):
        raise ValueError('Expected raw counts')
    if not (cdf.min()>=0 and cdf.max()<=1 and np.diff(cdf).min()>=-1.e-5):
        raise ValueError('Invalid expert probabilities')

    # Use fixed scales. Even an entirely new acquisition never needs other people.
    zeros = ((x==0).mean()-.2)*4
    marker = np.eye(6)
    cols = [1.,*marker,zeros]
    spread = (cdf*(1-cdf))@WIDTHS
    expected = (1-cdf)@WIDTHS
    local = expected[2:].mean(0)
    ref = np.log1p(y.astype(float))
    z = np.log1p(x.astype(float))
    visible = np.log1p(query.astype(float))
    sd = np.maximum(.25,z.std(0))
    relative = (visible-z.mean(0))/sd
    # A rare high reading or a missing marker changes which expert is reliable.
    cols.extend([((x==0).mean(0).max()-.5)*2,(y==0).mean(0)-.5,
                 ref.std(0)-.75, (visible.mean(1,keepdims=True)-z.mean()),
                 np.max(abs(relative),axis=1,keepdims=True)-2,
                 np.max(abs(relative[:,2:4]),axis=1,keepdims=True)-1,
                 expected[0]-local,abs(expected[0]-local),local-ref.mean(0),
                 spread[0]-spread[2:].mean(0), spread[0]-.4, spread[2]-.4,
                 ((cdf[0]-cdf[2])**2)@WIDTHS])
    return np.clip(np.stack(np.broadcast_arrays(*cols),axis=-1),-3,3)


def moments(cdf,target):
    """Per cell and target, loss of a mixture is w.T @ gram @ w."""
    err = np.moveaxis(cdf,0,2).astype(float)-(target[...,None,None]<=GRID[:-1])
    err *= np.sqrt(WIDTHS)
    return err@err.swapaxes(-1,-2)


def objective(theta,z,gram,weight):
    coef = theta.reshape(z.shape[1],-1)
    probs = softmax(z@coef,axis=1)
    projected = (gram@probs[...,None])[...,0]
    loss = (probs*projected).sum(1)
    # Weak shrinkage toward constant mixing keeps rare contexts from dominating.
    penalty = np.full_like(coef,0.00015)
    penalty[0] = 0.00001
    grad = z.T@((2*weight)[:,None]*probs*(projected-loss[:,None]))
    return weight@loss+np.sum(penalty*coef**2), (grad+2*penalty*coef).ravel()


def fit(z,gram,weight,variant):
    if (variant not in COLUMNS or z.ndim!=2 or gram.shape!=(len(z),len(EXPERTS),len(EXPERTS))
            or weight.shape!=(len(z),) or weight.min()<=0 or not np.isclose(weight.sum(),1)):
        raise ValueError('Unrecognized fit or unbalanced rows')
    design = np.ascontiguousarray(z[:,:COLUMNS[variant]])
    # Without cell features all rows of one participant and target have the same weights.
    if variant!='adaptive':
        design,index = np.unique(design,axis=0,return_inverse=True)
        mass = np.bincount(index,weights=weight)
        grouped = np.zeros((len(mass),len(EXPERTS),len(EXPERTS)))
        np.add.at(grouped,index,weight[:,None,None]*gram)
        gram,weight = grouped/mass[:,None,None],mass
    start = np.zeros(design.shape[1]*len(EXPERTS))
    opt = minimize(objective,start,args=(design,gram,weight),method='L-BFGS-B',jac=True,
                   options={'ftol':1.e-10,'gtol':1.e-7,'maxiter':250})
    if not opt.success:
        raise ArithmeticError(opt.message)
    return opt.x.reshape(design.shape[1],-1).tolist()


def combine(z,cdf,coef):
    coef = np.asarray(coef)
    weights = softmax(z[...,:len(coef)]@coef,axis=-1)
    return np.einsum('ntk,kntg->ntg',weights,cdf).clip(0,1).astype(np.float32)


def predict(x,y,query,bank,fit_record):
    """Run on a single person's five previously issued distributions in their declared order."""
    if fit_record['experts']!=list(EXPERTS) or set(fit_record['fits'])!=set(COLUMNS):
        raise ValueError('Wrong trained models')
    cdf = np.stack([bank[name] for name in EXPERTS])
    z = features(x,y,query,cdf)
    return {name:combine(z,cdf,fit_record['fits'][name]) for name in COLUMNS}
