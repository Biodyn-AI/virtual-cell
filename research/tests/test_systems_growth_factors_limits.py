import numpy as np
from scripts import systems_growth_factors_limits as m


def test_opposing_requirements_and_asymmetry():
    # One lab loses t against its best, the other loses 2*(1-t).
    sites=[(np.array([[1.,0.]]),np.ones(1),0.),(np.array([[0.,2.]]),np.ones(1),0.)]
    record=m.bracket(sites)
    assert record['lower']<=2/3<=record['upper']
    assert record['upper']-record['lower']<1.e-7


def test_internal_zero_and_nonuniform_group_weights():
    r=np.array([[1.,-2.],[-1.,2.],[3.,-6.]])
    sites=[(r,np.array([.5,.25,.25]),.1),(-r,np.array([.2,.7,.1]),.2)]
    record=m.bracket(sites)
    assert record['lower']<=-.1<=record['upper']
    assert record['upper']-record['lower']<1.e-7


def test_all_bounds_contain_dense_oracle_within_grid_spacing():
    rng=np.random.default_rng(921)
    sites=[(rng.normal(size=(11,2)),np.full(11,1/11),.5) for _ in range(2)]
    record=m.bracket(sites)
    t=np.linspace(0,1,100001)
    grid=np.array([t,1-t])
    optimum=min(np.maximum.reduce([w@abs(r@grid)-b for r,w,b in sites]))
    assert record['lower']<=optimum<=record['upper']+.00003
