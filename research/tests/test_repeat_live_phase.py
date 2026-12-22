"""Literal small calculations before fitting any real pilot."""
from itertools import permutations
import numpy as np
import pytest
import torch
from scripts.repeat_live_phase import steps,normalize,align,features,predict,combined,NAMES,ARMS


def series():
    # Chronological values in reverse storage order, with unequal speeds.
    t=np.arange(17.)
    seq=np.stack([t**2,.1*t,t**2,.25*t],1)[None,:,:]
    x=np.array([[4.,9.,1.,1.,6.]])
    return seq,x


def test_causal_baseline_estimates():
    seq,x=series()
    mask=np.array([np.arange(17)<11])
    a=steps(seq,mask,x)
    assert a.shape==(1,4,17)
    for j in range(4):
        prior=seq[0,4:11,:]
        speed=lambda t: np.linalg.norm(seq[0,t,2:]-seq[0,t+1,2:])
        values=[prior[:,0],prior[:,1],np.array([speed(i) for i in range(4,10)])]
        delta=[v-u.mean() for v,u in zip([seq[0,j,0],seq[0,j,1],speed(j)],values)]
        expected=[seq[0,j,0],seq[0,j,1],-2*j-1,-.1,speed(j),9-.5*j,1,(9-.5*j)/6,
                  *delta,*[d/max(.05,v.std()) for d,v in zip(delta,values)],
                  seq[0,j,0]-100,seq[0,j,1]-.4,7/13]
        np.testing.assert_allclose(a[0,j],expected,atol=1.e-6,rtol=1.e-6)
    seq[0,11:]=1.e3
    np.testing.assert_array_equal(a,steps(seq,mask,x))
    old=a[0,1:].copy()
    seq[0,0]=500.
    np.testing.assert_array_equal(old,steps(seq,mask,x)[0,1:])


def test_minimal_history_and_gap():
    seq,x=series()
    mask=np.array([np.arange(17)<5])
    x[:,3:]=0.
    z=steps(seq,mask,x)
    np.testing.assert_array_equal(z[:,:,[7,10,13]],0.)
    assert np.isfinite(z).all()
    mask[0,7]=True
    with pytest.raises(ValueError):
        steps(seq,mask,x)


def test_countdown_against_enumeration():
    torch.manual_seed(3)
    e=torch.randn(6,4,4,dtype=torch.float64,requires_grad=True)
    total=[]
    for p in permutations(range(4)):
        z=torch.stack([sum(e[:,p[j],q+j] for j in range(4-q)) for q in range(4)],1)
        total.append(z)
    torch.testing.assert_close(align(e,False),total[0])
    torch.testing.assert_close(align(e,True),torch.stack(total).mean(0))
    align(e,False).sum().backward()
    np.testing.assert_array_equal(e.grad[0].numpy(),np.triu(np.ones((4,4))))


def test_scaling_ignores_queries():
    x=np.array([[0,2],[4,2],[1,2]],dtype='f')
    z=np.arange(12,dtype='f').reshape(3,4,1)
    normalize(x,2)
    normalize(z,2)
    np.testing.assert_allclose(x,[[-1,0],[1,0],[-.5,0]])
    np.testing.assert_allclose(z.ravel(),(np.arange(12)-3.5)/np.arange(8).std(),atol=1.e-6)


def test_masking_and_training_isolation():
    torch.set_num_threads(1)
    rng=np.random.default_rng(42)
    x=rng.normal(size=(80,125)).astype('f')
    z=rng.normal(size=(80,4,17)).astype('f')
    y=np.arange(72)%6
    new_x,new_z=features(x,z,'no_lineage')
    expected=[*range(7),37,38,39,67,68]
    np.testing.assert_array_equal(np.flatnonzero((new_x==0).all(0)),expected)
    np.testing.assert_array_equal(np.flatnonzero((new_z==0).all((0,1))),[5,6,7])
    np.testing.assert_array_equal(x==0,False)
    np.testing.assert_array_equal(features(x,z,'no_history')[1][:,:,8:],0.)
    p=predict(x,z,y,'aligned',34201,updates=8)
    z[-1]+=3.
    shifted=predict(x,z,y,'aligned',34201,updates=8)
    np.testing.assert_array_equal(shifted[:-1],p[:-1])
    assert p[-1]!=shifted[-1]
    direct=predict(x,z,y,'static',34201,updates=8)
    z[:]=0.
    np.testing.assert_array_equal(direct,predict(x,z,y,'static',34201,updates=8))


def test_fixed_blend_and_controls():
    bank=np.arange(15).reshape(5,3,1)/20
    ans=combined(bank,np.array([.5]),np.array([.9]),16,.1)
    assert len(ARMS)==5 and len(NAMES)==len(set(NAMES))==12
    np.testing.assert_allclose(ans[0,-1],.5*(.5*bank[ARMS.index('aligned')].mean()+.35)+.05)
    np.testing.assert_allclose(combined(bank,np.array([.5]),np.array([.9]),0,0.)[:,-1],0.)
