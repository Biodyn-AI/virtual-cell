"""Cross-check slope breakpoint minimization on synthetic paired historical assays."""
import numpy as np
from scripts import systems_pause_scale as s
from scripts import systems_pause_scale_verify as check
from test_systems_pause_scale import naive


def test_slope_crossings_with_zero_and_negative_predictions():
    rng = np.random.default_rng(16)
    for n in (1,3,200):
        for x in (rng.normal(size=n),rng.integers(-2,3,n),np.zeros(n)):
            y = rng.integers(-8,9,n).astype(float)
            g = rng.integers(0,7,n)
            mass = rng.integers(0,5,(171,7)).astype(float)
            a,loss = naive(x,y,g,mass)
            test = check.bound(x,y,g,mass)
            np.testing.assert_allclose(test,loss,atol=1.e-10,rtol=0.)
            check.optimal(x,y,mass[0,g],a[0],loss[0])


def test_nonnegative_scale_geometry():
    rng = np.random.default_rng(1023)
    x = rng.normal(size=(10,16))
    x[:,1] = 0.
    x[2] = 0.
    y = rng.normal(size=(10,16))
    for z in (2.*x,y):
        report = s.geometry(x,z,np.arange(10))
        assert check.geometry(x,z,np.arange(10),report)<1.e-10
