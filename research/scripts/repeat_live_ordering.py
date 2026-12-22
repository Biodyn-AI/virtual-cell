"""Image-specific top-tenth capture and matched concordance by recording."""
from itertools import combinations
import numpy as np
from numba import njit


def labels(names):
    if len(set(names))!=len(names) or any('+' in k for k in names):
        raise ValueError('Require unique single-method names')
    return names[:-1]+[a+'+'+b for a,b in combinations(names[:-1],2)]+names[-1:]


@njit
def counts(u,v,value,start,end):
    greater=0
    equal=0
    for j in range(start,end):
        other=(u[j]+v[j])*.5
        greater+=other>value
        equal+=other==value
    return greater,equal


@njit
def accumulate(x,left,right,images,units):
    """Loop only over events and their own image. Each pair is exact."""
    total=np.zeros((2,2,units,len(left)))
    ties=np.zeros((2,2,len(left)))
    for i in range(len(images)):
        r,start,mid,resolved,end=images[i]
        positives=mid-start
        for j in range(len(left)):
            u=x[left[j]]
            v=x[right[j]]
            for a in range(start,mid):
                value=(u[a]+v[a])*.5
                hp,tp=counts(u,v,value,start,mid)
                hn,tn=counts(u,v,value,mid,resolved)
                # Reuse known negatives for the all-decisions endpoint.
                for k in range(1,-1,-1):
                    n=resolved-start
                    if k==0:
                        extra,tied=counts(u,v,value,resolved,end)
                        hn+=extra
                        tn+=tied
                        n=end-start
                    negative=n-positives
                    remain=n-10*(hp+hn)
                    tied=tp+tn
                    if remain>=10*tied:
                        total[k,0,r,j]+=1.
                    elif remain>0:
                        total[k,0,r,j]+=remain/(10.*tied)
                        ties[k,0,j]+=tied>1
                    if negative:
                        total[k,1,r,j]+=(negative-hn-.5*tn)/negative
                        ties[k,1,j]+=tn/negative
    return total,ties


def summarize(p,field,hour,lag):
    """Keep every recording. Zero-denominator units enter the resampling frame."""
    if (len(p)!=len(field) or not field.shape==hour.shape==lag.shape
            or not np.isfinite(lag).all() or not np.all((0.<=p)&(p<=1.))):
        raise ValueError('Mismatched or nonfinite inputs')
    units,f=np.unique(field,return_inverse=True)
    order=np.lexsort((-np.sign(lag.astype(float)),hour,f))
    start=np.r_[0,np.flatnonzero((np.diff(f[order])!=0)|(np.diff(hour[order])!=0))+1]
    y=lag[order]
    images=[]
    notes=[dict(images=0,positive_only=0,small=0,crowded=0) for _ in range(2)]
    den=np.zeros((2,2,len(units)))
    limit=np.zeros_like(den)
    for a,b in zip(start,np.r_[start[1:],len(y)],strict=True):
        positives=int((y[a:b]>0).sum())
        if not positives:
            continue
        r=f[order[a]]
        resolved=a+int((y[a:b]>=0).sum())
        images.append((r,a,a+positives,resolved,b))
        for k,n in enumerate([int(b-a),int(resolved-a)]):
            note=notes[k]
            note['images']+=1
            note['small']+=positives*int(n<10)
            note['crowded']+=positives*int(10*positives>n)
            den[k,0,r]+=positives
            limit[k,0,r]+=min(positives,n/10.)
            if n>positives:
                den[k,1,r]+=positives
                limit[k,1,r]+=positives
            else:
                note['positive_only']+=positives
    if not images:
        raise ValueError('No recorded splits')
    singles=np.arange(p.shape[1]-1)
    left,right=np.triu_indices(len(singles),1)
    left,right=(np.r_[singles,offset,len(singles)] for offset in (left,right))
    total,ties=accumulate(np.ascontiguousarray(p[order].T,dtype=float),left,right,
                          np.array(images,dtype=np.int64),len(units))
    if not np.all(total<=limit[:,:,:,None]+1.e-10) or (total<0.).any():
        raise ValueError('Score outside feasible support')
    return total,den,limit,ties,notes
