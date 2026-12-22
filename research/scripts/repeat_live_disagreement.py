"""Adapt division risk to which of two model families gives the higher warning."""
import numpy as np
from scipy.special import expit,logit
from scripts.repeat_live_switch import learn
from scripts.repeat_live_synchrony import rotate

METHODS=tuple('disagreement_'+label for label in ('birth','direction','unsigned','constant',
              'rotated','weak','strong','no_rates','uniform','removed','joint'))


def members(birth,d):
    """Tree higher, equal, timing higher within each birth group."""
    level=np.column_stack([np.maximum(-d,0.),1.-abs(d),np.maximum(d,0.)])
    return np.column_stack([(1.-birth[:,None])*level,birth[:,None]*level])


def inputs(z):
    trees=z[:,2:4].mean(1)
    timing=z[:,4:6].mean(1)
    d=(timing-trees)/(timing+trees+.00001)
    status=np.where(timing>=2*trees,2,np.where(trees>=2*timing,0,1))
    rates=logit(z[:,:2].clip(1.e-5,.99999))
    base=logit(z[:,[3,5]].mean(1).clip(1.e-5,.99999))
    adjusted=expit(base[:,None]+(rates[:,1]-rates[:,0])[:,None]*np.array([.5,1.]))
    return np.column_stack([z[:,2:],adjusted]),d,status


def forecasts(z,birth,hours,field,idx,y):
    n=len(y)
    if (z.shape!=(len(hours),6) or any(v.shape!=hours.shape for v in (birth,field,idx))
            or not (0<=z.min()<=z.max()<=1) or not np.isin(birth,[0,1]).all()
            or y.shape!=(n,) or not np.isin(y,[0,1]).all()
            or not np.array_equal(np.unique(hours[:n]),np.arange(24,36,2))
            or not np.array_equal(np.unique(hours[n:]),np.arange(36,48,2))):
        raise ValueError('Require aligned probabilities and completed early labels only')
    sources,d,_=inputs(z)
    full=members(birth,d)
    share=y.sum()/(y.sum()+32.)
    center=np.array([0.,1.-share,0.,0.,share,0.])
    weights={}
    gaps=[]

    def fit(mode,design,prior=center,penalty=.125):
        x=sources[:,:len(prior)]
        w,gap=learn(x[:n],design[:n],y,field[:n],prior,penalty)
        weights['disagreement_'+mode]=w.tolist()
        pred=((design[n:]@w)*x[n:]).sum(1)
        replay=sum(design[n:,k]*(x[n:]@row) for k,row in enumerate(w))
        error=abs(replay-pred).max()
        if error>1.e-11:
            raise ArithmeticError('Source interpolation failed')
        gaps.extend([gap,float(error)])
        return pred

    rotated=d[rotate(field,hours,idx)]
    predictions=[fit('birth',np.column_stack([1-birth,birth])),
                 fit('direction',full[:,:3]+full[:,3:]),
                 fit('unsigned',members(birth,abs(d))[:,[1,2,4,5]]),
                 fit('constant',np.ones((len(z),1))),
                 fit('rotated',members(birth,rotated)),
                 fit('weak',full,penalty=.03125),fit('strong',full,penalty=.5),
                 fit('no_rates',full,prior=np.array([0.,1.-share,0.,share])),
                 fit('uniform',full,prior=np.full(6,1./6))]
    joint=fit('joint',full)
    fixed=np.asarray(weights['disagreement_joint'])[[1,4]][birth[n:].astype(int)]
    predictions.extend([(fixed*sources[n:]).sum(1),joint])
    return np.column_stack(predictions).clip(0,1),dict(weights=weights,maximum_gap=max(gaps))
