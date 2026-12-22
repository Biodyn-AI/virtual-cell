"""Calibrate disagreements in cumulative isotope shares with conserved labeled mass."""
import numpy as np
from scipy.optimize import root

from scripts import repeat_citrate_redistribution as base


ARMS = ('bias','no_bias','shared','square','weak','strong','rotated','joint')
NAMES = ['boundary/'+k for k in ARMS[:-1]]+['boundary566']


def design(features, arm):
    """Express a correction to five cumulative shares as six channel corrections."""
    # The kth column adds mass at k and removes it at k+1.
    edges = np.eye(6)[:,:5]-np.eye(6)[:,1:]
    if arm=='shared':
        return edges@features
    if arm=='bias':
        features = features[:,:,-1:]
    elif arm=='no_bias':
        features = features[:,:,:-1]
    return (edges[None,:,:,None]*features[:,None]).reshape(len(features),6,-1)


def contrasts(x, mass):
    cumulative = (x/mass[:,None,None]).cumsum(2)[:,:,:-1]
    return (cumulative-cumulative.mean(1,keepdims=True)).transpose(0,2,1)


def check_stationary(x, y, w, penalty, square, b):
    """Independently solve the gradient equations for this strictly convex fit."""
    def loss_and_gradient(coefficients):
        error = x @ coefficients-y
        if square:
            loss, derivative = error**2/2, error
        else:
            loss = np.sqrt(error**2+.01)
            derivative = error/loss
        gradient = np.einsum('i,ij,ijk->k',w,derivative,x)
        return w@loss.sum(1)+penalty*np.sum(coefficients**2)/2, gradient+penalty*coefficients

    check = root(lambda c: loss_and_gradient(c)[1], np.zeros_like(b), method='lm',
                 options={'xtol':1.e-12})
    loss, grad = loss_and_gradient(check.x)
    discrepancy = float(abs(check.x-b).max())
    if not (check.success and abs(grad).max()<2.e-10 and discrepancy<1.e-7
            and abs(loss-loss_and_gradient(b)[0])<=1.e-11):
        raise ArithmeticError('Unverified boundary coefficients')
    return discrepancy


def checked_fit(x, y, w, penalty, square):
    """Keep the original Newton solution even if the BFGS check loses precision."""
    try:
        return (*base.solve_fit(x,y,w,penalty,square,True), 'bfgs')
    except ArithmeticError as error:
        if str(error) != 'Independent objective mismatch':
            raise
        b, gradient, _ = base.solve_fit(x,y,w,penalty,square,False)
        return b, gradient, check_stationary(x,y,w,penalty,square,b), 'lm'


def forecast(d, x, y, held):
    """Use only the six prior spectra for the receiving specimens."""
    if (x.shape!=(len(d),6,6) or y.shape!=(len(d),6) or not len(held)
            or held.shape!=(len(held),6,6) or np.unique(d).size<3
            or any(not np.isfinite(t).all() or t.min()<0 for t in (x,y,held))):
        raise ValueError('Require nested forecasts and complete training profiles')
    m, h = x[:,0].sum(1), held[:,0].sum(1)
    if (min(m.min(),h.min())<=0 or abs(y.sum(1)-m).max()>1.e-10
            or abs(x.sum(2)-m[:,None]).max()>1.e-10 or abs(held.sum(2)-h[:,None]).max()>1.e-10):
        raise ValueError('Mismatched labeled totals')
    original,info = base.forecast(x,m,d,y,held,h)
    prior = original[base.NAMES.index('redistribute/diagonal')]
    anchor = np.asarray(info['anchor'])
    residual = (y-np.einsum('e,nek->nk',anchor,x))/m[:,None]
    start = np.einsum('e,nek->nk',anchor,held)/h[:,None]
    _,ids,count = np.unique(d,return_inverse=True,return_counts=True)
    uniform = 1./(count[ids]*len(count))
    fit_weights = uniform*m/(uniform@m)
    raw = contrasts(x,m)
    scale = max(1.e-6,np.sqrt(uniform@(raw**2).sum((1,2))))
    unit = max(1.e-6,np.sqrt(uniform@(residual**2).mean(1)))

    def features(v):
        return np.concatenate([v/scale,np.full((len(v),5,1),.5)],axis=2)

    train,query = features(raw),features(contrasts(held,h))
    records,estimates = {},[]
    for arm in ARMS:
        inputs = np.roll(train,1,axis=0) if arm=='rotated' else train
        penalty = {'weak':.0625,'strong':1.}.get(arm,.25)
        b,g,err,solver = checked_fit(design(inputs,arm),residual/unit,fit_weights,
                                     penalty,arm=='square')
        change = design(query,arm)@b
        proposal = start+unit*change
        p = base.project(proposal)
        offset = proposal-p
        if (abs(change.sum(1)).max()>1.e-11 or not np.isfinite(p).all()
                or abs(p.sum(1)-1.).max()>1.e-12
                or abs(p*(offset.max(1,keepdims=True)-offset)).max()>1.e-11):
            raise ArithmeticError('Unverified boundary or projection')
        records[arm] = dict(coefficients=b.tolist(),gradient=g,replay=err,verified_by=solver)
        estimates.append(p*h[:,None])
    return np.stack(estimates),dict(anchor=anchor.tolist(),baseline=prior.tolist(),
         scale=float(scale),unit=float(unit),methods=records,
         replay=max(r['replay'] for r in records.values()),
         gradient=max(r['gradient'] for r in records.values()))
