"""A strictly local estimate of the most recent division rate from visible daughter ages."""
import numpy as np
from scipy.special import logit

METHODS = tuple('forward_' + k for k in (
    'blind','lag','half_count','constant_count','intensity','weak','strong','gentle',
    'reverse','peer','fresh_rate','blind_rate','rolling','joint'))


def images(x,field):
    """Treat a six-hour rate as one observation per recording and issue time."""
    if (x.ndim!=2 or x.shape[1]!=30 or not len(x) or field.shape!=(len(x),)
            or not np.isfinite(x).all() or not np.isfinite(field).all()
            or not np.isin(x[:,0],np.arange(24,48,2)).all()
            or not np.isin(x[:,[2,5]],[0.,1.]).all() or np.any(x[:,1]<2.)
            or np.any(x[:,10]<0.)):
        raise ValueError('Require historical tracking features and eligible clocks')
    groups,first,idx,n = np.unique(np.column_stack([field,x[:,0]]),axis=0,
                                  return_index=True,return_inverse=True,return_counts=True)
    hours = np.arange(24,x[:,0].max()+2,2)
    if (len(hours)<7 or len(groups)!=len(np.unique(field))*len(hours)
            or not np.array_equal(groups[:,1],np.tile(hours,len(np.unique(field))))):
        raise ValueError('The recording prefix has missing images')
    if not np.array_equal(x[first[idx],9:11],x[:,9:11]):
        raise ValueError('Population and rate must be common within each image')
    population = np.exp(x[first,9].astype(float))
    if np.max(abs(population-np.rint(population)))>.001 or np.any(n>np.rint(population)):
        raise ValueError('Invalid visible cell count')
    daughters = (x[:,2]==1)&(x[:,1]<6.)
    return dict(count=np.rint(population),rate=x[first,10].astype(float),eligible=n,
                group=idx,hour=groups[:,1],recording=groups[:,0],
                older=np.bincount(idx,daughters*(1.-.5*x[:,5])),
                daughters=np.bincount(idx,daughters.astype(float)))


def estimate(frame,i,b,events=1.,half=False,constant=False):
    """Subtract births aged two through six hours from the approximate six-hour count."""
    count = frame['count']
    n = count[i]
    exposure = 3.*n if constant else n+count[i-1]+count[i-2]
    total = 2.*frame['rate'][i]*exposure
    represented = .5*frame['daughters'][i] if half else frame['older'][i]
    fresh = np.maximum(0.,total-represented)
    blind = total*n/exposure
    def rate(c):
        return (b*(events+c)/(events+b*n)).clip(1.e-5,.99)
    u,v = rate(fresh),rate(blind)
    return logit(u)-logit(v),u,v


def forecasts(x,field,scores):
    """Scores are pilot frequency, unprojected guard mean and clipped raw peer mean."""
    frame = images(x,field)
    if scores.shape!=(len(x),3) or not 0.<=scores.min()<=scores.max()<=1.:
        raise ValueError('Expected aligned probability inputs')
    keep = x[:,0]>=36
    i = frame['group'][keep]
    b,g,peer = scores[keep].astype(float).T
    if np.any(b<=0.) or np.any(b>=1.) or np.ptp(b)!=0.:
        raise ValueError('The original pilot frequency must be constant in the issue block')
    shift,fresh,blind = estimate(frame,i,b)
    def adjust(change,starting=g):
        # Odds update with no need to clip the starting score at the endpoints.
        multiplier = np.exp(change)
        return starting*multiplier/(1.-starting+starting*multiplier)
    def old_rate(j):
        n = frame['count'][j]
        return np.minimum(.99,b*(4.+6.*n*frame['rate'][j])/(4.+3.*n*b))
    rolling = (old_rate(i)+old_rate(i-1)+old_rate(i-2))/3.
    return np.column_stack([
        g,adjust(estimate(frame,i-1,b)[0]),adjust(estimate(frame,i,b,half=True)[0]),
        adjust(estimate(frame,i,b,constant=True)[0]),
        adjust(shift*frame['eligible'][i]/frame['count'][i]),
        adjust(estimate(frame,i,b,.25)[0]),adjust(estimate(frame,i,b,4.)[0]),
        adjust(.5*shift),adjust(-shift),adjust(shift,peer),
        fresh,blind,rolling,adjust(shift)])
