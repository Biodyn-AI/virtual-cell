"""Cross-fit separate mixtures for participant means and within-person contrasts."""
import numpy as np
from scipy.optimize import isotonic_regression

from scripts.repeat_five_simplex import select, BLEND
from scripts.repeat_surface_score import GRID, WIDTHS

METHODS = ('component_tied','component_tied_mean','component_tied_cell','component_half',
           'component_common','component_original','component_new','component_joint')


def blocks(total, mean_cdf, counts):
    """Split the saved total error products using only the two first moments."""
    if (total.shape!=(len(mean_cdf),len(mean_cdf)) or mean_cdf.shape[1:]!=(64,)
            or counts.ndim!=1 or not counts.size):
        raise ValueError('Need one aligned mean per method and observed marker counts')
    mean_error = mean_cdf - (counts[:,None]<=GRID[:-1]).mean(0)
    between = (mean_error*WIDTHS) @ mean_error.T
    return between, total-between


def products(cdf, counts):
    """Independent decomposition before aggregating over cells."""
    residual = cdf-(counts[:,None]<=GRID[:-1])
    mean = residual.mean(1)
    centered = ((residual-mean[:,None])*np.sqrt(WIDTHS)).reshape(len(mean),-1)
    return (mean*WIDTHS)@mean.T, (centered@centered.T)/len(counts)


def fit(grams, held, first=120):
    """Never use the held lab to normalize errors or choose a regularizer."""
    if (grams.ndim!=5 or len(grams)!=2 or grams.shape[2]!=6 or grams.shape[-1]!=grams.shape[-2]
            or not 1<first<grams.shape[-1]):
        raise ValueError('Expected paired site and marker products')
    training = grams if held is None else np.delete(grams,held,axis=1)
    if not np.isfinite(training).all():
        raise ValueError('Nonfinite training inputs')
    n=grams.shape[-1]
    full=list(range(n))
    history={}
    def learn(key, risk, columns, blends):
        w,record=select(risk,None,columns,0,blends)
        history[key]=record
        return w

    def separate(label, columns, blends=BLEND):
        a=learn(label+'_mean',training[0],columns,blends)
        b=learn(label+'_cell',training[1],columns,blends)
        return np.stack((a,b))

    joint=separate('all',full)
    single=learn('tied',training.sum(0),full,BLEND)
    tied=np.stack((single,single))
    w=np.stack([tied,np.stack((single,joint[1])),np.stack((joint[0],single)),.5*(tied+joint),
                separate('common',full,(0.,)),separate('original',full[:first]),
                separate('new',[0]+full[first:]),joint])
    if w.min()<0 or np.max(abs(w.sum(-1)-1))>=1e-10:
        raise ArithmeticError('Invalid mixture weights')
    return w,history


def project(raw,widths=WIDTHS):
    """Weighted isotonic projection followed by bounded clipping."""
    if (raw.ndim!=2 or not raw.size or raw.shape[1]!=len(widths)
            or not np.isfinite(raw).all() or not np.all(np.isfinite(widths)&(widths>0))):
        raise ValueError('Expected a finite rectangular grid and positive widths')
    fitted=raw.copy()
    for i in np.flatnonzero(np.any(np.diff(raw,axis=1)<0,axis=1)):
        fitted[i]=isotonic_regression(raw[i],weights=widths).x
    # Cumulative residuals are nonnegative and vanish between distinct fitted levels.
    residual=np.cumsum(widths*(raw-fitted),axis=1)
    derivative=np.diff(fitted,axis=1)
    gap=max(0.,-residual.min(),abs(residual[:,-1]).max(),-derivative.min(),
            np.abs(derivative*residual[:,:-1]).max())
    length=np.cumsum(widths)
    scale=length[None,:]-np.r_[0.,length[:-1]][:,None]
    for i in {0,len(raw)//2,len(raw)-1}:
        total=np.cumsum(raw[i]*widths)
        sums=total[None,:]-np.r_[0.,total[:-1]][:,None]
        means=np.divide(sums,scale,out=np.full_like(sums,np.inf),where=scale>0)
        lower=np.minimum.accumulate(means[:,::-1],axis=1)[:,::-1]
        direct=np.maximum.accumulate(lower,axis=0).diagonal()
        gap=max(gap,abs(fitted[i]-direct).max())
    if not gap<1.e-10:
        raise ArithmeticError('Projection failed optimality checks')
    return fitted.clip(0,1),float(gap)


def issue(cdf,weights):
    """Apply the centered mixture and add only the difference in predicted means."""
    if (cdf.ndim!=3 or cdf.shape[2]!=64 or weights.shape!=(len(METHODS),2,len(cdf))
            or np.min(weights)<0 or not np.max(abs(weights.sum(-1)-1))<1e-10):
        raise ValueError('Require one paired mixture per forecast')
    primary,within=weights.transpose(1,0,2)
    shift=(primary-within)@cdf.mean(1)
    raw=(within@cdf.reshape(len(cdf),-1)).reshape(len(weights),len(cdf[0]),64)+shift[:,None]
    predictions,gap=project(raw.reshape(-1,64))
    return predictions.reshape(raw.shape),gap
