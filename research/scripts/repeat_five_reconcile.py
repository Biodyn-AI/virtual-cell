"""Reconcile marker rank densities with estimated threshold crossings."""
import numpy as np

DIRECT=('reconcile_uniform','reconcile_long','reconcile_shuffled','reconcile_direct')
METHODS=DIRECT+('reconcile_fit_uniform','reconcile_fit_long','reconcile_fit_shuffled','reconcile')


def allocate(reference,rows,length):
    """Match cell masses and interval widths by alternating row and column scaling."""
    if (reference.shape!=(len(rows),len(length)) or not len(rows)
            or not np.isfinite(reference).all() or reference.min()<=0
            or not np.isfinite(rows).all() or not np.isfinite(length).all()
            or min(rows.min(),length.min())<0 or abs(rows.mean()-length.sum())>1.e-12):
        raise ValueError('Incompatible positive densities or marginal totals')
    keep=rows>0
    pieces=length>0
    values=np.zeros_like(reference,dtype=float)
    if not keep.any() or not pieces.any():
        return values,dict(mass=float(max(length.max(),rows.max())),log_contrast=0.,steps=0)
    target=length[pieces]*len(rows)
    mass=rows[keep,None]
    source=reference[np.ix_(keep,pieces)]
    # Piece widths are a column scaling of the reference. The first column
    # normalization cancels them, even for the one bin split at the threshold.
    block=source.copy().astype(float)
    for step in range(1,2049):
        block*=target/block.sum(0)
        block*=mass/block.sum(1,keepdims=True)
        gap=abs(block.sum(0)-target).max()/len(rows)
        if gap<1.e-12:
            break
    else:
        raise ArithmeticError('No verified rank allocation')
    values[np.ix_(keep,pieces)]=block
    log_ratio=np.log(block)-np.log(source)
    residual=log_ratio-log_ratio[:1]-log_ratio[:,:1]+log_ratio[:1,:1]
    error=max(abs(values.sum(1)-rows).max(),abs(values.mean(0)-length).max())
    contrast=abs(residual).max()
    if not np.isfinite(contrast+error) or contrast>1.e-10 or error>1.e-11:
        raise ArithmeticError('Invalid margins or scaling')
    return values,dict(mass=float(error),log_contrast=float(contrast),steps=step)


def reconcile(prob,q):
    """Expected ranks under a uniform population density and per-cell crossing probabilities."""
    if (prob.shape!=(len(q),6,16) or q.shape!=(len(q),6) or not len(q)
            or not np.isfinite(q).all() or q.min()<0 or q.max()>1
            or np.max(abs(prob.sum(2)-1.))>1.e-10):
        raise ValueError('Invalid per-cell rank or threshold probabilities')
    edges=np.arange(17)/16.
    prediction=np.zeros_like(q,dtype=float)
    checks=dict(mass=0.,log_contrast=0.,steps=0)
    for j,f in enumerate(1.-q.mean(0)):
        # Clipping the common edges splits a bin at its true internal boundary.
        for weights,bounds in ((1.-q[:,j],np.minimum(edges,f)),(q[:,j],np.maximum(edges,f))):
            values,info=allocate(prob[:,j],weights,np.diff(bounds))
            prediction[:,j]+=values@((bounds[:-1]+bounds[1:])*.5)
            for key,v in info.items():checks[key]=max(checks[key],v)
    checks['rank_mean']=float(abs(prediction.mean(0)-.5).max())
    if checks['rank_mean']>1.e-10:
        raise ArithmeticError('Expected rank was not centered')
    return prediction,checks
