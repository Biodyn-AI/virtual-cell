"""Small brute-force sorting and positive-negative enumeration before optimization."""
from itertools import combinations
import numpy as np
from scripts.repeat_live_ordering import summarize,labels


def naive(p,f,h,lag):
    units=np.unique(f)
    expand=[*p.T[:-1],*[(u+v)/2 for u,v in combinations(p.T[:-1],2)],p[:,-1]]
    out=np.zeros((2,2,len(units),len(expand)))
    denominator=np.zeros(out.shape[:-1])
    limit=np.zeros_like(denominator)
    ties=np.zeros((2,2,len(expand)))
    for i,unit in enumerate(units):
        for t in np.unique(h[f==unit]):
            for k,subset in enumerate([lag==lag,lag>=0]):
                ii=(f==unit)&(h==t)&subset
                y=lag[ii]>0
                n=len(y)
                if not y.any():
                    continue
                denominator[k,0,i]+=y.sum()
                limit[k,0,i]+=min(y.sum(),n/10.)
                if not y.all():
                    denominator[k,1,i]+=y.sum()
                    limit[k,1,i]+=y.sum()
                for j,q in enumerate(expand):
                    s=q[ii]
                    cut=np.sort(s)[::-1][int(np.ceil(n/10))-1]
                    share=(n/10.-sum(s>cut))/sum(s==cut)
                    for a in s[y]:
                        out[k,0,i,j]+=1. if a>cut else share if a==cut else 0.
                        if a==cut and sum(s==cut)>1 and 0<share<1:
                            ties[k,0,j]+=1
                        if not y.all():
                            out[k,1,i,j]+=np.mean([1. if a>b else .5 if a==b else 0. for b in s[~y]])
                            ties[k,1,j]+=np.mean(s[~y]==a)
    return out,denominator,limit,ties


def test_brute_force_panels():
    rng=np.random.default_rng(350)
    f=np.repeat([0,5,7,9],[1,30,19,23])
    h=rng.integers(3,size=len(f))
    lag=rng.integers(-2,3,len(f))
    lag[f==0]=1
    lag[f==7]=-1
    p=rng.integers(6,size=(len(f),5))/5.
    p[:,0]=.5
    i=rng.permutation(len(f))
    out,den,limit,ties,note=summarize(p[i],f[i],h[i],lag[i])
    for a,b in zip([out,den,limit,ties],naive(p,f,h,lag),strict=True):
        np.testing.assert_allclose(a,b,rtol=0.,atol=2.e-12)
    np.testing.assert_allclose(out[:,:,:,0],den*np.array([.1,.5])[None,:,None],atol=2.e-12)
    assert note[0]['positive_only']>0 and note[1]['positive_only']>0
    assert labels(['a','b','c','r'])==['a','b','c','a+b','a+c','b+c','r']


def test_capacity_and_interrupted_tracks():
    p=np.column_stack([np.arange(12)[::-1]/12.,np.ones(12)])
    f=np.zeros(12)
    h=np.zeros(12)
    y=np.array([1]*3+[0]*5+[-1]*4)
    out,den,limit,ties,note=summarize(p,f,h,y)
    np.testing.assert_allclose(limit[:,0,0],[1.2,.8])
    np.testing.assert_allclose(out[:,:,:,0],limit)
    np.testing.assert_allclose(ties[:,:,1],3)
    assert note[0]['small']==0 and note[1]['small']==3
    assert note[1]['crowded']==3
