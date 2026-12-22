"""Use measured phase residence and optical rank intervals to read native cell-cycle states."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from sklearn.linear_model import Ridge


def phase_mass(durations):
    if durations.ndim!=2 or durations.shape[1]!=3 or np.any(durations<=0):
        raise ValueError('Three positive measured phase durations are required')
    time=durations.sum(axis=1)
    rate=brentq(lambda r:2*np.mean(np.exp(-r*time))-1.,1e-10,5.)
    bounds=np.column_stack([np.zeros(len(time)),np.cumsum(durations,axis=1)])
    weights=-np.diff(np.exp(-rate*bounds),axis=1).mean(axis=0)/rate
    return float(rate),weights/weights.sum()


def intervals(values,mass):
    # All states at an experimentally indistinguishable coordinate span one common interval.
    unique,index=np.unique(values,return_inverse=True)
    weights=np.bincount(index,weights=mass,minlength=len(unique))
    end=np.cumsum(weights);start=np.r_[0.,end[:-1]]
    return start[index],end[index]


def observation(q,lo,hi,width=.12):
    return (ndtr((hi-q)/width)-ndtr((lo-q)/width))/(hi-lo)


def projection(features,states,phase_weights):
    dna=states[:,3]
    groups=np.where(dna<.01,0,np.where(dna<1.,1,2))
    counts=np.bincount(groups,minlength=3)
    if np.min(counts)==0:raise ValueError('Empty model phase')
    mass=(np.full(len(dna),1./len(dna)) if phase_weights is None else np.asarray(phase_weights)[groups]/counts[groups])
    physical=np.where(groups==0,0.,np.minimum(dna,1.))
    cdks=intervals(states[:,5],mass);replication=intervals(physical,mass)
    p21=np.mean(intervals(states[:,6],mass),axis=0)
    out=[]
    for start in range(0,len(features),32):
        rows=features[start:start+32]
        kernel=observation(rows[:,0,None],*cdks)*observation(rows[:,1,None],*replication)*mass
        out.extend((kernel@p21)/kernel.sum(axis=1))
    return np.asarray(out)


def corrected_bank(x,y,q,curves,priors,directs):
    estimates={};feature_rows=np.vstack([x,q])
    for pop,mass in priors.items():
        for mode,states in curves.items():
            raw=projection(feature_rows,states,mass)
            corrected=raw[len(x):]+Ridge(4.).fit(x,y-raw[:len(x)]).predict(q)
            label=pop+'_'+mode
            estimates['phase_raw_'+label]=raw[len(x):]
            estimates['phase_residual_'+label]=corrected
            estimates['phase_blend_'+label]=.5*(corrected+directs['extra'])
    for mode in curves:
        estimates['phase_legacy_blend_'+mode]=.5*(directs['residual_'+mode]+directs['extra'])
    estimates['phase_direct_blend']=.5*(directs['ridge4']+directs['extra'])
    return estimates
