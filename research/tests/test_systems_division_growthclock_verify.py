import numpy as np
from scripts import systems_division_growthclock as m
from scripts import systems_division_growthclock_verify as review


def test_direct_solutions_for_every_duration_and_refit():
    rng = np.random.default_rng(1034)
    count = np.arange(5,98)
    raw = rng.normal(3,.09,(len(count),97,2))
    p = rng.random(len(count))
    for mode in m.FITS:
        expected = review.features(raw,count,p,mode)
        np.testing.assert_allclose(m.design(raw,count,p,mode),expected,rtol=0.,atol=1.e-11)


def test_native_clock_and_boundaries():
    obs=[(j,j,0,0,j+1.,2.) for j in range(220)]
    links=[(j,j+1) for j in range(219) if j!=199]
    keys=[8,196,219]
    raw=m.trace(obs,links,4,keys,[[2,2],[49,49],[54.75,4.75]])
    review.projection(obs,links,4,keys,raw,np.array([5,97,10]))
    raw[1,96,0]+=.001
    with np.testing.assert_raises(AssertionError):
        review.projection(obs,links,4,keys,raw,np.array([5,97,10]))

