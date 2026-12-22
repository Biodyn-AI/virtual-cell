"""Use observed visible-to-hidden protein associations to adjust a rank forecast."""
import numpy as np
from scipy.stats import rankdata

from scripts.repeat_percentile_projection import project
from scripts.repeat_percentile_score import percentile

DIRECT=('moments_base','moments_naive','moments_shuffled','moments_direct')
METHODS=DIRECT+('moments_fit_base','moments_fit_naive','moments_fit_shuffled','moments')


def design(visible):
    """Use a common scale for all visible rows and remove side-specific means."""
    if (visible.ndim!=2 or visible.shape[1]!=5 or len(visible)<=128
            or not np.isfinite(visible).all() or visible.min()<0):
        raise ValueError('Expected five visible protein counts with paired and query rows')
    ranks=(rankdata(visible,method='average',axis=0)-.5)*(2./len(visible))-1.
    i,j=np.triu_indices(5)
    features=np.column_stack([ranks,visible>0,ranks[:,i]*ranks[:,j]])
    features=(features-features.mean(0))/np.maximum(features.std(0),.2)
    return tuple(part-part.mean(0) for part in (features[:128],features[128:]))


def discrepancy(r,q,y,blend,proof=None):
    """Subtract the apparent moment change explained by unequal visible cross-products."""
    n=len(q)
    if (r.shape!=(128,25) or q.shape!=(n,25) or not n or y.shape!=(128,6)
            or blend.shape!=(n,6) or not np.isfinite(blend).all()
            or np.max(abs(blend.mean(0)-.5))>1.e-11 or blend.min()<0 or blend.max()>1):
        raise ValueError('Require exactly 128 paired labels and a centered query blend')
    g=(percentile(y)-.5)*(128./127.)*((n-1.)/n)
    p=blend-.5
    a,b=r.T@r/128.,q.T@q/n
    target=q.T@p/n
    d=r.T@g/128.-target
    lhs=b+.01*np.eye(25)
    linear=np.linalg.solve(lhs,target)
    corrected=d-(a-b)@linear
    if proof is not None:
        replay=r.T@(g-r@linear)/128.-q.T@(p-q@linear)/n
        proof['discrepancy']=max(proof['discrepancy'],float(abs(corrected-replay).max()))
        proof['equations']=max(proof['equations'],float(abs(lhs@linear-target).max()))
    return b,d,corrected


def forecasts(people):
    """Return all four direct predictions from paired annotations in one cohort."""
    proof=dict(equations=0.,discrepancy=0.)
    blocks=[]
    rng=np.random.default_rng(490)
    for x,y,p in people:
        r,q=design(x)
        b,d,e=discrepancy(r,q,y,p,proof)
        shifted=discrepancy(r,q,y[rng.permutation(128)],p,proof)[2]
        blocks.append((q,p,b,np.column_stack([d,shifted,e])))
    system=np.mean([b for _,_,b,_ in blocks],axis=0)+.25*np.eye(25)
    target=np.mean([rhs for _,_,_,rhs in blocks],axis=0)
    shared=np.linalg.solve(system,target)
    proof['equations']=max(proof['equations'],float(abs(system@shared-target).max()))
    values=[]
    for q,p,b,observed in blocks:
        local=np.linalg.solve(b+4.*np.eye(25),observed-b@shared)
        error=np.max(abs(b@(local+shared)+4.*local-observed))
        proof['equations']=max(proof['equations'],float(error))
        increments=np.split(q@(shared+local),3,axis=1)
        values.append(np.stack([p]+[project(p+v) for v in increments]))
    if max(proof.values())>1.e-10:
        raise ArithmeticError('Unverified cross-moment calculation')
    return values,proof
