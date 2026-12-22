from dataclasses import replace
import math
import numpy as np
from scipy import sparse
import pytest

from vhcell import systems_assembly as a
from vhcell.systems_translation import Clocks


def example(n=6):
    x=np.arange(1,n+1,dtype=float)
    c=Clocks(4*x,35*x,210*x,x)
    v=np.ones(n,bool)
    groups=a.membership(np.array(list("abcdef")[:n]),v,dict(first=["a","b","c","c"],second=["b","d"],
                         duplicate=["c","b","a"],single=["a","x"]))
    return c,v,groups


def test_complex_minima_and_conservation():
    _,v,links=example()
    np.testing.assert_array_equal(links.getnnz(0),[1,2,1,1,0,0])
    x=np.array([[4,5,2,1,6,5],[1,1,1,1,1,1]],float)
    rho=a.orphans(x,links)
    np.testing.assert_allclose(rho,[[1,1.75,0,0,0,0],[0]*6])
    assert np.all((rho>=0)&(rho<=x/2))
    np.testing.assert_allclose(x-rho+rho,x)
    no=a.membership(np.array(list("abcdef")),~v,dict(first=["a","b"]))
    np.testing.assert_array_equal(a.orphans(x,no),np.zeros_like(x))
    y=np.array([[1.,4.,1.,1.,1.,1.]])
    partners=sparse.csr_matrix((np.array([.5,.5]),([1,1],[0,2])),shape=(6,6))
    assert a.orphans(y,partners,mode="geometric")[0,1]==1.5


def test_shuffling_matched():
    _,v,links=example()
    flag=np.array([0,0,0,1,1,1],bool)
    alt=a.shuffle(links,flag,v)
    np.testing.assert_array_equal(links.getnnz(0),alt.getnnz(0))
    np.testing.assert_array_equal(links@flag.astype(int),alt@flag.astype(int))
    np.testing.assert_array_equal(alt.toarray(),a.shuffle(links,flag,v).toarray())


def test_independent_scalar_mixture():
    z=np.array([.1,1.,-.7,-.02])
    u=np.array([.15,-.3,-.25,0.])
    sigma=.17
    b,d,w=a.mixture(z,u,sigma)
    states=[(active,width) for active in (0,1) for width in (0,.05,.15,.45,1.35,4.05)]
    weights=[1/12]*12
    for j in range(41):
        rows=[]
        for y,prior in zip(z,u):
            terms=[]
            for weight,(present,scale) in zip(weights,states):
                var=sigma*sigma+scale**2
                terms.append(weight*math.exp(-.5*(y-present*prior)**2/var)/math.sqrt(var))
            rows.append([t/sum(terms) for t in terms])
        if j<40:
            weights=[(1/12+sum(p))/(len(z)+1) for p in zip(*rows)]
    np.testing.assert_allclose(w,weights,atol=1.e-12)
    C=[sum(t*present*m for t,(present,s) in zip(row,states)) for row,m in zip(rows,u)]
    P=[sum(t*(y-present*m)*s*s/(s*s+sigma*sigma) for t,(present,s) in zip(row,states))
       for row,m,y in zip(rows,u,z)]
    np.testing.assert_allclose(b,C,atol=1.e-12)
    np.testing.assert_allclose(d,P,atol=1.e-12)
    for invalid in (0.,-1.,np.nan):
        with pytest.raises(ValueError):
            a.mixture(z,u,invalid)


def test_rest_tied_clock_and_onset():
    c,v,links=example()
    zero=np.zeros(len(v))
    q=zero+.45
    c=replace(c,rna=c.delay*math.log(2))
    m=a.integrate(zero,zero,c,q,links,16)
    np.testing.assert_array_equal(m,np.ones_like(zero))
    effect=np.linspace(-2,2,len(v))
    late=a.integrate(zero,effect,c,q,links,256)
    early=a.integrate(effect,zero,c,q,links,256)
    swapped=a.integrate(zero,effect,c,q,links,256,times=(720,1440))
    np.testing.assert_allclose(swapped,early)
    assert early[-1]>late[-1]>1.
    assert early[0]<late[0]<1.
    assert np.isfinite(early).all()
    with pytest.raises(ValueError):
        a.integrate(effect,zero,c,q,links,15)


def test_controlled_field():
    c,v,links=example()
    rna=np.array([.4,.6,.1,-.3,.12,np.nan])
    u=np.array([.3,.2,-.04,.1,-.3,0])
    known=np.array([True,False]*3)
    v[-1]=False
    p=np.where(v,rna*.5,0.)
    q=np.full_like(rna,.45)
    bank,info,post=a.forecasts(rna,u,known,p,[.1,.2],.5,c,c.rna,q,links,sparse.eye(6,format="csr"))
    assert list(bank)==list(a.MODES) and len(bank)==16
    assert info["max_gap"]<.001
    assert np.isfinite(list(bank.values())).all() and not np.array(list(bank.values()))[:,-1].any()
    assert not post[:,-1].any()
    assert np.all(np.abs(post[:,:-1])<2)
