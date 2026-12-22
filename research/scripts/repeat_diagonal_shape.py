"""Center correction using normalized flank shape. No label roster dependencies."""
import hashlib
import numpy as np
from scipy.interpolate import PchipInterpolator

MODES=('shape','noflags','raw','unscaled','midpoint_shape','location')
PRIORITY=('shape_tabicl_median','shape_tabdpt_median','shape_tabicl_mean','shape_tabdpt_mean')


def screen(x):
    if x.ndim!=2 or x.shape[1]!=4 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Require a full finite four-flank screen')


def encode(name,x):
    screen(x)
    if name not in MODES: raise ValueError(name)
    center=x[:,1:3].mean(1) if name=='midpoint_shape' else PchipInterpolator([-2.,-1.,1.,2.],x,axis=1)(0.)
    scale=np.maximum(20.,np.ptp(x,axis=1))
    normalized=(x-center[:,None])/scale[:,None]
    flags=np.column_stack(((x==0).any(1),(x==100).any(1),(x>100).any(1)))
    features=np.column_stack((normalized,flags))
    if name=='raw': features=x
    if name=='noflags': features=normalized
    if name=='location': features=np.column_stack((features,(center-100)/scale,20/scale))
    if name in ('raw','unscaled'): scale=np.ones(len(x))
    return features,center,scale


def infer(x):
    screen(x)
    return bool(x.min()==0),bool(x.max()==100 and np.count_nonzero(x==100)*100>=x.size)


def clip(predictions,bounds):
    return np.clip(predictions,0 if bounds[0] else -np.inf,100 if bounds[1] else np.inf)


def forecast(x,y,query,modes,predict):
    if y.shape!=(len(x),) or not np.isfinite(y).all(): raise ValueError('invalid calibration')
    bounds=infer(query)
    predictions={}
    for mode in modes:
        a,c,s=encode(mode,x)
        q,m,d=encode(mode,query)
        residual=(y-c)/s
        for model in ('tabdpt','tabicl'):
            raw=predict(model,a.copy(),residual.copy(),q.copy(),4)
            assert raw.shape==(2,len(query)) and np.isfinite(raw).all()
            for summary,values in zip(('mean','median'),raw):
                predictions[f'{mode}_{model}_{summary}']=clip(m+d*values,bounds)
    return predictions


def folds(site,pair):
    assigned=np.full(len(pair),-1)
    for label in np.unique(site):
        within=site==label
        groups,counts=np.unique(pair[within],return_counts=True)
        order=sorted(zip(groups,counts),key=lambda p:(-p[1],hashlib.sha256(('362/'+p[0]).encode()).hexdigest()))
        sizes=np.zeros(4,dtype=int)
        for key,n in order:
            fold=sizes.argmin()
            assigned[within&(pair==key)]=fold
            sizes[fold]+=n
        assert np.all(sizes>0)
    assert np.min(assigned)>=0
    return assigned


def training_mask(validation,plate):
    unavailable=sorted(set(plate[validation])-{''})
    return (~validation)&~np.isin(plate,unavailable)


def scoring(error,pair,site):
    results={}
    for label in sorted(set(site)):
        keep=site==label
        results[str(label)]=float(np.mean([error[keep&(pair==p)].mean() for p in sorted(set(pair[keep]))]))
    results['balanced']=float(np.mean(list(results.values())))
    return results


def choose(scores):
    low=min(scores[k]['balanced'] for k in PRIORITY)
    return next(k for k in PRIORITY if scores[k]['balanced']<=low+1.e-12)
