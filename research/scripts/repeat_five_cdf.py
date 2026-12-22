"""Combine ordinal protein forecasts and joint threshold probabilities on a count grid."""
import numpy as np
from scipy.optimize import isotonic_regression
from scripts.repeat_surface_network import GRID
from scripts.repeat_five_sweep_rank import category_masses

ORDINAL=('rerank_direct','rerank_long','cumulative_plain','cumulative_direct')
METHODS=('reference','smoothed')+tuple('ordinal_'+k for k in ORDINAL)+('anchor_uniform',)+tuple(
    'anchor_'+k for k in ORDINAL)+('anchor_mean',)


def base_cdf(y):
    """Keep strictly positive mass on every interval, including those without observations."""
    # A uniform continuous log-count prior rounded to the closest grid point.
    logged=np.log1p(GRID)
    width=(logged[:-1]+logged[1:])/(2.*logged[-1])
    totals=(y[:,:,None]<=GRID[:-1]).sum(0)
    return (totals+.25*width)/(len(y)+.25)


def integral(density,levels):
    """Integrate each cell's uniform-within-bin rank probabilities up to the supplied levels."""
    return density@np.clip(16.*levels[None,:]-np.arange(16)[:,None],0.,1.)


def interpolate(raw,index,anchors):
    """Rescale each segment without changing the order or internal mass ratios."""
    result=np.empty_like(raw)
    left=-1
    a=b=0.
    for j,right in enumerate([*index,raw.shape[1]]):
        u=raw[:,right,None] if right<raw.shape[1] else 1.
        v=anchors[:,j,None] if j<len(index) else 1.
        segment=slice(left+1,right+1)
        if left+1<raw.shape[1]:
            if np.any(u<=a):
                raise ArithmeticError('No base probability between anchors')
            result[:,segment]=b+(v-b)*((raw[:,segment]-a)/(u-a))
        a,b,left=u,v,right
    return result


def forecasts(y,p,cuts,q):
    """Return twelve CDFs on each participant's original rows and all six markers."""
    if (y.shape!=(128,6) or y.dtype.kind not in 'ui' or y.min()<0 or p.ndim!=4
            or not p.shape[1] or p.shape!=(4,p.shape[1],6,16) or q.shape!=(p.shape[1],6,7)
            or not np.isfinite(p).all() or p.min()<=0 or np.max(abs(p.sum(3)-1.))>1.e-10
            or np.max(abs(p.mean(1)-1./16))>1.e-10 or not (0<=q.min()<=q.max()<=1)
            or cuts.shape!=(6,7) or not np.isin(cuts,GRID[:-1]).all() or (cuts[:,1:]<cuts[:,:-1]).any()):
        raise ValueError('Require reference counts, four balanced densities and valid thresholds')
    out=np.empty((len(METHODS),p.shape[1],6,len(GRID)-1))
    out[0]=(y[:,:,None]<=GRID[:-1]).mean(0)
    out[1]=base_cdf(y)
    for j in range(6):
        masses,_=category_masses(q[:,j],cuts[j])
        anchors=np.cumsum(masses[:,:-1],axis=1)
        index=np.searchsorted(GRID,np.unique(cuts[j]))
        out[6,:,j]=interpolate(out[1,:,j],index,anchors)
        for k in range(4):
            raw=integral(p[k,:,j],out[1,0,j])
            out[k+2,:,j]=raw
            out[k+7,:,j]=interpolate(raw,index,anchors)
        out[-1,:,j]=interpolate(out[2:6,:,j].mean(0),index,anchors)
    if not (-1.e-12<=out.min()<=out.max()<=1.+1.e-12) or np.min(np.diff(out,axis=-1))< -1.e-12:
        raise ArithmeticError('Nonmonotone count distribution')
    return out.clip(0.,1.)


def verify(cdf,y,p,cuts,q):
    """Replay with interval masses and a separate isotonic solver."""
    assert cdf.shape==(12,len(q),6,len(GRID)-1)
    peak=0.
    for j in range(6):
        ordered=np.sort(y[:,j])
        freq=np.searchsorted(ordered,GRID[:-1],side='right')
        spacing=np.diff(np.log1p(GRID))
        prior=(np.r_[0.,spacing]+np.r_[spacing,0.])*.5
        levels=(freq+.25*prior.cumsum()[:-1]/prior.sum())/128.25
        peak=max(peak,abs(cdf[0,:,j]-freq/128.).max(),abs(cdf[1,:,j]-levels).max(),
                 abs(cdf[2:6,:,j].mean(1)-levels).max())
        edges=np.r_[0.,levels,1.]
        bins=np.linspace(0.,1.,17)[:,None]
        # Rows give the mass of each uniform rank bin in each count interval.
        lengths=np.minimum(bins[1:],edges[1:])-np.maximum(bins[:-1],edges[:-1])
        mass=p[:,:,j]@(16.*np.maximum(lengths,0.))
        peak=max(peak,abs(mass.cumsum(2)[:,:,:-1]-cdf[2:6,:,j]).max())
        values,starts,weights=np.unique(cuts[j],return_index=True,return_counts=True)
        means=np.add.reduceat(1.-q[:,j],starts,axis=1)/weights
        fit=np.stack([isotonic_regression(row,weights=weights).x for row in means])
        bounds=np.r_[0,np.searchsorted(GRID,values)+1,len(GRID)]
        targets=np.diff(fit,axis=1,prepend=0.,append=1.)
        assert np.allclose(cdf[6:,:,j][:,:,bounds[1:-1]-1],fit,rtol=0.,atol=1.e-11)
        flat=np.broadcast_to(np.diff(edges),mass.shape[1:])
        for k,raw in enumerate([flat,*mass,mass.mean(0)]):
            result=np.empty_like(raw)
            for i,(l,r) in enumerate(zip(bounds[:-1],bounds[1:])):
                part=raw[:,l:r]
                result[:,l:r]=part/part.sum(1,keepdims=True)*targets[:,i,None]
            peak=max(peak,abs(result.cumsum(1)[:,:-1]-cdf[6+k,:,j]).max())
    assert peak<1.e-9,peak
    return float(peak)
