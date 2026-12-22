"""Preserve a predicted citrate profile while learning changes among a donor's tumors."""
import numpy as np

from scripts import repeat_citrate_redistribution as base

ARMS = ('zero','constant','pair','square','weak','strong','rotated','joint')
NAMES = ['deviation/'+k for k in ARMS[:-1]]+['deviation560']


def deviations(x, mass, donors):
    """Subtract each donor's pooled composition at each specimen's measured mass."""
    residual = x.copy()
    for person in np.unique(donors):
        rows = donors==person
        share = mass[rows]/mass[rows].sum()
        residual[rows] -= np.multiply.outer(share, x[rows].sum(0))
    return residual


def allocate(z, mass, totals):
    """Euclidean projection with fixed margins using row and column dual shifts."""
    active = totals>0
    values = z[:,active]
    n, k = values.shape
    if not k or mass.min()<=0 or totals.min()<0 or abs(mass.sum()-totals.sum())>1.e-12:
        raise ValueError('Inconsistent allocation constraints')
    # The correction is the orthogonal projection of the constraint residual
    # onto the space of additive row and column effects. Clipping solves the
    # nonnegative primal step exactly for the current dual variables.
    shift = np.zeros_like(values)
    for _ in range(10000):
        p = np.maximum(0., values+shift)
        row = mass-p.sum(1)
        col = totals[active]-p.sum(0)
        if max(abs(row).max(),abs(col).max())<1.e-13:
            break
        shift += row[:,None]/k+col[None,:]/n-row.sum()/(n*k)
    else:
        raise ArithmeticError('Unresolved allocation constraints')
    # Recover the two multipliers independently from the first row and column.
    dual = shift[:,:1]+shift[:1,:]-shift[0,0]
    slack = p-values-dual
    error = max(abs(row).max(),abs(col).max(),-slack.min(),abs(slack*p).max(),abs(shift-dual).max())
    if not error<1.e-11:
        raise ArithmeticError('Invalid projection certificate')
    result = np.zeros_like(z)
    result[:,active] = p
    return result,float(error)


def floor(truth, proposed):
    """Move excess within rows to prove attainability of the column discrepancy."""
    if (truth.shape!=proposed.shape or truth.ndim!=2 or truth.shape[1]!=6
            or not np.isfinite(truth).all() or not np.isfinite(proposed).all()
            or min(truth.min(),proposed.min())<0
            or abs(truth.sum(1)-proposed.sum(1)).max()>1.e-11):
        raise ValueError('Nonnegative profiles must share the measured mass')
    columns = truth.sum(0)
    diff = columns-proposed.sum(0)
    removed = truth*np.divide(diff.clip(0),columns,out=np.zeros_like(diff),where=columns>0)
    deficit = (-diff).clip(0)
    projection = truth-removed
    if deficit.sum()>0:
        projection += removed.sum(1,keepdims=True)*deficit/deficit.sum()
    value = .5*abs(diff).sum()/len(truth)
    if (min(projection.ravel()) < -1.e-12 or abs(projection.sum(0)-proposed.sum(0)).max()>1.e-10
            or abs(projection.sum(1)-truth.sum(1)).max()>1.e-10
            or abs(.5*abs(projection-truth).sum()/len(truth)-value)>1.e-10):
        raise ArithmeticError('Unattained triangle bound')
    return float(value)


def forecast(d, x, y, held):
    """Reconstruct both starting profiles from nested donors without query outcomes."""
    if (x.shape!=(len(d),6,6) or y.shape!=(len(d),6) or not len(held)
            or held.shape!=(len(held),6,6) or np.unique(d).size<3
            or any(not np.isfinite(t).all() or t.min()<0 for t in (x,y,held))):
        raise ValueError('Require nested forecasts and complete training profiles')
    m = x[:,0].sum(1)
    h = held[:,0].sum(1)
    if (min(m.min(),h.min())<=0 or abs(y.sum(1)-m).max()>1.e-10
            or abs(x.sum(2)-m[:,None]).max()>1.e-10 or abs(held.sum(2)-h[:,None]).max()>1.e-10):
        raise ValueError('Mismatched labeled totals')
    original,info = base.forecast(x,m,d,y,held,h)
    prior = original[base.NAMES.index('redistribute/diagonal')]
    anchor = np.asarray(info['anchor'])
    pair = np.einsum('e,nek->nk',anchor,held)
    _,indices,sizes = np.unique(d,return_inverse=True,return_counts=True)
    mask = sizes[indices]>1
    if not mask.any():
        raise ValueError('Need multiple tumors in training')
    w = 1./sizes[indices[mask]]
    w /= w.sum()
    design = deviations(x,m,d)[mask].transpose(0,2,1)
    target = deviations(y,m,d)[mask]-design@anchor
    scale = max(np.sqrt(w@(target**2).mean(1)),1.e-6)
    design /= scale
    target /= scale
    query = deviations(held,h,np.zeros(len(h))).transpose(0,2,1)
    forecast_rows,records = [],{}
    for arm in ARMS:
        b = np.zeros(6)
        gradient = replay = 0.
        if arm not in ('zero','constant'):
            response = target.copy()
            if arm=='rotated':
                for donor in np.unique(d[mask]):
                    rows = d[mask]==donor
                    response[rows] = np.roll(response[rows],1,axis=0)
            penalty = {'weak':.0625,'strong':1.}.get(arm,.25)
            b,gradient,replay = base.solve_fit(design,response,w,penalty,arm=='square',True)
        total = (pair if arm=='pair' else prior).sum(0)
        proposed = np.outer(h/h.sum(),total)
        if arm!='constant':
            proposed += query@(anchor+b)
        projected,residual = allocate(proposed,h,total)
        records[arm] = dict(coefficients=b.tolist(),gradient=gradient,replay=replay,projection=residual)
        forecast_rows.append(projected)
    return np.stack(forecast_rows),dict(anchor=anchor.tolist(),baseline=prior.tolist(),
            scale=float(scale),methods=records,replay=max(r['replay'] for r in records.values()))
