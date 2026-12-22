import numpy as np
from scripts import systems_growth_contextual_limits as m


def test_context_can_matter_and_unequal_intercepts():
    # An expert loses one point at the first laboratory, the other loses two at the second.
    a=(np.array([[1.,0.]]),np.zeros(1),np.ones(1),np.array([0]),.1)
    b=(np.array([[0.,2.]]),np.zeros(1),np.ones(1),np.array([1]),.2)
    one=m.bracket([a,b],False)
    two=m.bracket([a,b],True)
    assert one['lower']<=1.9/3-.1<=one['upper']
    assert two['lower']<=-.1<=two['upper']
    assert one['upper']-one['lower']<1.e-7


def test_split_against_direct_grid():
    rng=np.random.default_rng(933)
    cases=[]
    a,b=np.mgrid[0:1:401j,0:1:401j]
    grid=[]
    for i in range(2):
        x=rng.normal(size=(8,2))
        y=rng.normal(size=8)
        v=rng.dirichlet(np.ones(8))
        g=(np.arange(8)%3==0).astype(int)
        cases.append((x,y,v,g,.3))
        grid.append(sum(v[j]*abs(x[j,0]-y[j]+(x[j,1]-x[j,0])*(a if g[j]==0 else b))
                        for j in range(len(x)))-.3)
    proof=m.bracket(cases,True)
    oracle=np.maximum(*grid).min()
    assert proof['lower']<=oracle<=proof['upper']+.005
    assert proof['upper']-proof['lower']<.000011
