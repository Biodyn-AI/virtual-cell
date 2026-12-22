"""Read the actual Lang observations and the authors' direct empirical pseudotime reconstruction."""
import numpy as np
from scipy.signal import find_peaks
from scipy.special import ndtr
from sklearn.linear_model import Ridge


def cycle_markers(cyclin):
    peaks=find_peaks(cyclin,distance=600,prominence=.1*np.ptp(cyclin))[0]
    if len(peaks)<4:raise ValueError('Missing stable native peaks')
    origins=[]
    for peak in peaks[2:4]:
        downstream=cyclin[peak:peak+361]
        end=int(np.argmin(downstream))
        cutoff=(downstream[0]+downstream[end])/2.
        origins.append(int(peak+np.flatnonzero(downstream[:end+1]<=cutoff)[0]))
    return origins


def native_projection(x,prb,p21,use_dna,durations):
    age=np.arange(len(prb))/len(prb);w=np.exp(-np.log(2)*age);w/=sum(w)
    def interval(v):
        _,index=np.unique(v,return_inverse=True)
        end=np.cumsum(np.bincount(index,weights=w));return np.r_[0.,end[:-1]][index],end[index]
    def kernel(q,bounds):
        lo,hi=bounds
        return (ndtr((hi-q)/.12)-ndtr((lo-q)/.12))/(hi-lo)
    edge=np.cumsum(durations)/sum(durations)
    dna=np.clip((age-edge[0])/(edge[1]-edge[0]),0.,1.)
    rb_bounds=interval(prb);dna_bounds=interval(dna);outcome=np.mean(interval(p21),axis=0)
    preds=[]
    for start in range(0,len(x),32):
        rows=x[start:start+32];likelihood=kernel(rows[:,0,None],rb_bounds)*w
        if use_dna:likelihood*=kernel(rows[:,1,None],dna_bounds)
        preds.extend((likelihood@outcome)/likelihood.sum(axis=1))
    return np.asarray(preds)


def project(x,y,q,extra,profiles,durations):
    pred={};features=np.vstack([x,q])
    for label,(rb,p21) in profiles.items():
        for name,use_dna in [('prb',False),('prb_dna',True)]:
            k=label+'_'+name;raw=native_projection(features,rb,p21,use_dna,durations)
            corrected=raw[len(x):]+Ridge(4.).fit(x,y-raw[:len(x)]).predict(q)
            pred[k+'_raw']=raw[len(x):];pred[k+'_residual']=corrected;pred[k+'_blend']=.5*(corrected+extra)
    return pred
