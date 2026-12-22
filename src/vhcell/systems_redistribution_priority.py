"""Fractional overlap of signed, chromosome-stratified top RNA changes."""
import numpy as np
from numba import njit


@njit
def _matches(signed_truth,p,spec,k):
    n = len(signed_truth)
    out = np.zeros(len(spec))
    values = np.empty(n)
    for m in range(len(spec)):
        a,b,w = int(spec[m,0]),int(spec[m,1]),spec[m,2]
        for j in range(n):
            values[j] = w*p[a,j]+(1.-w)*p[b,j]
        cut = np.partition(np.abs(values),n-k)[n-k]
        above,tied = 0,0
        kept,boundary = 0.,0.
        for j in range(n):
            magnitude = abs(values[j])
            if magnitude>cut:
                above += 1
                if values[j]*signed_truth[j]>0.:
                    kept += abs(signed_truth[j])
            elif magnitude==cut:
                tied += 1
                if values[j]*signed_truth[j]>0.:
                    boundary += abs(signed_truth[j])
        out[m] = kept+boundary*((k-above)/tied)
    return out


def matches(y,p,spec):
    if (y.ndim!=1 or not len(y) or p.ndim!=2 or p.shape[1]!=len(y)
            or not np.isfinite(y).all() or not np.isfinite(p).all()
            or spec.ndim!=2 or spec.shape[1]!=3 or not np.isfinite(spec).all()
            or not np.all((spec[:,:2]>=0)&(spec[:,:2]<len(p)))
            or not np.array_equal(spec[:,:2],np.floor(spec[:,:2]))
            or not np.all((spec[:,2]>=0.)&(spec[:,2]<=1.))):
        raise ValueError('Invalid ranking field')
    k = (len(y)+19)//20
    # Only the sparse signed target membership is needed for every prediction.
    magnitude = np.abs(y)
    cut = np.partition(magnitude,len(y)-k)[len(y)-k]
    above,tied = magnitude>cut,magnitude==cut
    selected = (above+tied*((k-above.sum())/tied.sum()))*np.sign(y)
    return _matches(selected,np.ascontiguousarray(p,dtype=float),spec,k)


def panel(y,reference,p,chrom,spec):
    """Preserve each replicate index and chromosome contribution, reference last."""
    if (y.ndim!=2 or reference.shape!=y.shape or p.shape[1:]!=y.shape
            or chrom.shape!=(len(y),) or y.shape[1] not in (2,3)):
        raise ValueError('Invalid assay axes')
    order,counts = np.unique(chrom,return_counts=True)
    # Include the experimental reference only as a stand-alone measurement.
    all_entries = np.array([*spec,(len(p),len(p),1.)],dtype=float)
    scores = np.empty((y.shape[1],len(order),len(all_entries)))
    for i,c in enumerate(order):
        hold = chrom==c
        for k in range(y.shape[1]):
            block = np.vstack((p[:,hold,k],reference[hold,k]))
            scores[k,i] = matches(y[hold,k],block,all_entries)
    return order,(counts+19)//20,scores


def ranks(hit):
    """Descending competition ranks. A tie occupies all of its positions."""
    return 1+np.searchsorted(np.sort(-np.asarray(hit)),-np.asarray(hit))


def best_draws(scores,draws,chunk=128):
    # A strictly dominated column cannot raise the maximum on a nonnegative draw.
    # Restrict dominance checks to a few point leaders. Retain all other rivals.
    if scores.shape[1]>256:
        top = np.argsort(-scores.sum(0),kind='stable')[:12]
        keep = np.ones(scores.shape[1],bool)
        for j in top:
            keep &= ~np.all(scores<scores[:,j:j+1],axis=0)
        scores = scores[:,keep]
    best = np.full(len(draws),-np.inf)
    for j in range(0,scores.shape[1],chunk):
        best = np.maximum(best,(draws@scores[:,j:j+chunk]).max(1))
    return best


def comparison(scores,n,draws,names,nominee,ids,chunk=128):
    """Compare hit rates against a reselected field for every draw and deletion."""
    field = scores[:,ids]
    if (len(ids)==0 or scores.shape!=(len(n),len(names)) or len(n)<2 or np.any(n<=0)
            or draws.shape[1]!=len(n) or (draws<0).any() or (draws.sum(1)<=0).any()):
        raise ValueError('Invalid comparison')
    own = scores[:,nominee]
    j = int(field.sum(0).argmax())
    gain = (draws@own-best_draws(field,draws,chunk))*100./(draws@n)
    omitted = np.ones((len(n),len(n)))-np.eye(len(n))
    differences = (omitted@own-(omitted@field).max(1))*100./(omitted@n)
    return dict(best=names[ids[j]],size=len(ids),hit_pct=100.*own.sum()/n.sum(),
                best_pct=100.*field[:,j].sum()/n.sum(),
                gain_pp=100.*(own.sum()-field[:,j].sum())/n.sum(),
                ci95=np.percentile(gain,[2.5,97.5]).tolist(),
                ci9975=np.percentile(gain,[.125,99.875]).tolist(),
                omissions_pp=differences.tolist())
