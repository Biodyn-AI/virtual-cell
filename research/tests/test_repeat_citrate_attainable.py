"""Tests for historical citrate error limits. No model is fitted to these minima."""
import numpy as np
import pytest
from scipy.optimize import linprog

from scripts.repeat_citrate_attainable import class_losses, pair_loss, required_fraction


def test_flat_pair_can_be_off_target():
    left = np.array([[.2, .5, .3]])
    truth = np.array([[.1, .6, .3]])
    assert pair_loss(left, left, truth) == pytest.approx(.1)


def test_weighted_median_can_lie_outside_segment():
    left = np.array([[.4, .6]])
    right = np.array([[.2, .8]])
    for p in (0., .3, 1.):
        truth = np.array([[p, 1-p]])
        assert pair_loss(left, right, truth) == pytest.approx(abs(p-np.clip(p, .2, .4)))


def test_no_shared_pair_can_pick_constant_tumor_specific_endpoints():
    x = np.broadcast_to(np.eye(6), (3,6,6)).copy()
    y = np.eye(6)[[0,1,1]]
    donors = np.array([3,3,7])
    by_person = class_losses(donors,x,y)
    assert list(by_person) == [unit+'_'+rule for unit in ('donor','tumor')
                              for rule in ('one','equal','pair','simplex')]
    for name,value in by_person.items():
        np.testing.assert_allclose(value, [.5 if name.startswith('donor') else 0., 0.], atol=1e-12)


def test_arbitrary_pair_beats_equal_pair_and_simplex_beats_both():
    x = np.eye(6)[None]
    y = np.array([[.6,.3,.1,0.,0.,0.]])
    for key,err in class_losses(np.array([1]),x,y).items():
        assert err[0] == pytest.approx(dict(one=.4,equal=.2,pair=.1,simplex=0.)[key.split('_')[1]])


def test_distinct_tumor_weights_match_independent_linear_program():
    rng = np.random.default_rng(42)
    for n in (1,3,8):
        x,y,z = rng.dirichlet(np.ones(6),size=(3,n))
        diff = (x-y).ravel()[:,None]
        rhs = (z-y).ravel()
        eye = np.eye(len(rhs))
        lp = linprog(np.r_[0.,np.ones(len(rhs))],
                     np.block([[diff,-eye],[-diff,-eye]]),np.r_[rhs,-rhs],
                     bounds=[(0.,1.)]+[(0.,None)]*len(rhs))
        assert lp.success
        assert pair_loss(x,y,z) == pytest.approx(lp.fun/(2*n),abs=1e-12)


def test_threshold_distinguishes_a_tie_from_positive_margin():
    assert required_fraction(lambda f: 1.+f) == (0.,0.)
    assert required_fraction(lambda f: f-1.) is None
    lo,hi = required_fraction(lambda f: 2*f-.3)
    assert lo <= .15 < hi and hi-lo < 1.e-10


@pytest.mark.parametrize('bad',[np.nan, -1., 2.])
def test_bad_mass_fails(bad):
    x = np.eye(6)[None]
    x[0,0,0] = bad
    with pytest.raises(ValueError):
        class_losses(np.array([0]), x, np.eye(6)[[0]])
