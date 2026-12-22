import numpy as np
import pytest
from scripts.repeat_five_support import METHODS,context,features,moments,fit,predict,original
from scripts import repeat_five_slopes as old


def example(seed,n=31):
    rng=np.random.default_rng(seed)
    x=rng.normal(size=(n,6,127))*.05
    p=rng.uniform(-.17,.17,(20,n,6))
    p=.5+p-p.mean(1,keepdims=True)
    ref=rng.integers(0,5,(3,128,5))
    y=rng.integers(0,4,(3,128,6))
    q=rng.integers(0,5,(n,5))
    return x,p,context(ref,y,q,1)[0],rng.random((n,6))


def test_reference_groups_against_pairwise_counts():
    rng=np.random.default_rng(16)
    x=rng.integers(0,4,(3,128,5))
    y=rng.integers(0,3,(3,128,6))
    q=np.vstack((x[0,:3],x[1,:2],np.full(5,10000)))
    v,exact=context(x,y,q,1)
    assert v.shape==(6,6,6)
    assert exact.tolist()==[any(np.array_equal(z,s) for s in x.reshape(-1,5)) for z in q]
    for i,z in enumerate(q):
        for j,(sources,k) in enumerate([([1],1.),([0,2],8.)]):
            counts=y[sources]
            ranks=.5*np.sign(counts[:,:,None]-counts[:,None,:]).mean(2)
            dist=4.*((np.sqrt(z+.375)-np.sqrt(x[sources]+.375))**2).sum(2)
            w=np.exp(-dist/2)
            w/=w.sum()+k
            np.testing.assert_allclose(v[i,:,j],w.sum(),atol=1.e-14)
            np.testing.assert_allclose(v[i,:,2+j],(w[:,:,None]*ranks).sum((0,1)),atol=1.e-14)
    np.testing.assert_array_equal(v[-1,:,:4],0.)
    med=np.median(x[1].sum(1))
    np.testing.assert_allclose(v[:,:,4],med/(med+64.))
    for j in range(6):
        np.testing.assert_allclose(v[:,j,5],((np.bincount(y[1,:,j])/128.)**3).sum())


def test_permutations_ties_and_input_validation():
    x=np.zeros((2,128,5),int)
    y=np.zeros((2,128,6),int)
    q=np.zeros((4,5),int)
    v,exact=context(x,y,q,0)
    np.testing.assert_array_equal(v[:,:,5],1.)
    np.testing.assert_array_equal(v[:,:,2:5],0.)
    assert exact.all()
    y[0,0]=2
    x[0,0]=2
    q[2]=1
    v,exact=context(x,y,q,0)
    u,match=context(x[::-1,::-1],y[::-1,::-1],q[::-1],1)
    np.testing.assert_allclose(v,u[::-1],atol=1.e-14)
    np.testing.assert_array_equal(exact,match[::-1])
    for refs,tags,rows,who in [(x[:1],y[:1],q,0),(x,y,q,2),(x,y,q-1,0),
                               (x,y[:,:126],q,0),(x,y,q+.5,0)]:
        with pytest.raises(ValueError):context(refs,tags,rows,who)


def test_directions_and_rotation():
    x,p,c,_=example(72)
    z=features(x,p,c)
    assert z.shape==(31,6,199)
    np.testing.assert_array_equal(z[:,:,:127],x)
    np.testing.assert_allclose(z[:,:,127:147],p.transpose(1,2,0)-.5)
    a=p[[15,12,19]].mean(0)-.5
    for j,term in enumerate([a,x[:,:,95]-a,x[:,:,96]-a,x[:,:,100]-x[:,:,95],
                             x[:,:,101]-x[:,:,96],p[5]-.5-a,p[12]-.5-a,p[19]-.5-a]):
        for group,k in enumerate([0,1,4,5]):
            raw=c[:,:,k]*term
            np.testing.assert_allclose(z[:,:,147+8*group+j],raw-raw.mean(0),atol=1.e-14)
    shifted=features(x,p,np.roll(c,1,axis=0))
    np.testing.assert_allclose(shifted[:,:,147:163],z[:,:,181:197])
    np.testing.assert_allclose(shifted[:,:,179:181],z[:,:,197:])
    for j in (0,1):
        raw=c[:,:,j+2]-c[:,:,j]*a
        np.testing.assert_allclose(z[:,:,179+j],raw-raw.mean(0),atol=1.e-14)
    with pytest.raises(ValueError):features(x,p[1:],c)


def study(seed):
    x,p,c,y=example(seed)
    z=features(x,p,c)
    g=moments(z,y)
    np.testing.assert_allclose(original(g),old.moments(x,y),atol=1.e-14,rtol=0.)
    return z,g


def test_nested_system_and_unseen_study():
    z,grams=zip(*(study(i) for i in range(4)))
    panels=dict(enumerate(grams))
    w,checks=fit(panels,0)
    assert list(checks)==list(METHODS) and max(checks.values())<1.e-10
    assert w.shape==(8,6,199)
    contaminated=panels|{0:np.full_like(grams[0],np.nan)}
    np.testing.assert_array_equal(w,fit(contaminated,0)[0])
    np.testing.assert_array_equal(w,fit({i:grams[i] for i in (1,2,3)},None)[0])
    with pytest.raises(ValueError):fit(contaminated,1)
    for i,indices in enumerate([np.r_[147:163,179:199],np.r_[147:155,179,181:199],
            np.r_[155:163,180:199],np.r_[179:199],np.r_[163:179,181:199],
            np.r_[147:163,179:181],np.r_[181:199],np.r_[181:199]]):
        np.testing.assert_array_equal(w[i][:,indices],0.)
    pred=predict(z[0],w)
    assert pred.shape==(8,31,6) and 0<=pred.min()<=pred.max()<=1
    np.testing.assert_allclose(pred.mean(1),.5,atol=1.e-12)
