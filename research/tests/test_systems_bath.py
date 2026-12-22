"""Concentration and exposure boundaries of the shared medium projection."""
import numpy as np
import pytest

from scripts import systems_bath as bath


class MockCell:
    species = ('E','Y','INS')
    initial_state = np.array([3.,1.,1.])
    sparsity = np.eye(3)
    def __call__(self,t,y):
        return np.array([-y[0],y[1],0.])


def test_density_scales_per_cell_exchange_only():
    c = MockCell()
    before = bath.Shared(c,['E','INS'],5.,True)
    y = c.initial_state.copy()
    for hour,r in [(0,4/7),(12,np.sqrt(4/7)),(24,1.),(25,1.)]:
        np.testing.assert_allclose(before(hour*3600,y),[-30_000*r,1.,0.])
    np.testing.assert_array_equal(y,c.initial_state)
    np.testing.assert_array_equal(before.sparsity,c.sparsity)
    assert before.species==c.species


def test_stimulus_resets_density_clock_to_constant_terminal_value():
    c = MockCell()
    after = bath.Shared(c,['E','INS'],3.,False)
    for t in (0.,300.,3600.,86400.):
        np.testing.assert_allclose(after(t,c.initial_state),[-50000.,1.,0.])
    base = bath.Shared(c,['E','INS'],50000.,False)
    np.testing.assert_array_equal(base(0.,c.initial_state),c(0.,c.initial_state))


def test_external_rows_and_volume_are_explicit():
    for ids,v in [([],1.),(['E','E'],1.),(['unknown'],1.),(['E'],0.),(['E'],-1.),(['E'],np.nan)]:
        with pytest.raises(ValueError):
            bath.Shared(MockCell(),ids,v,True)


def test_measured_grid_excludes_intermediate_extrema():
    t = np.arange(49)/4
    z = np.zeros((2,49))
    z[0,1] = 8.
    z[1,16] = -.12
    assert bath.sampled(z,t)==[0.,-.12]
    with pytest.raises(ValueError):
        bath.sampled(z[:,:40],t[:40])
