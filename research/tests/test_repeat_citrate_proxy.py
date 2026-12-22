import numpy as np
import pytest

from scripts.repeat_citrate_proxy import read_profile, combine, panel, controls, shuffle
from scripts.repeat_citrate_carbon import design, joint, carbon_map


def test_read_fraction_percent_and_incomplete_spectra():
    for scale in (1.,100.):
        values = np.array([.80,.21,0.,-.01])*scale
        q = read_profile(list(values),4,scale)
        np.testing.assert_allclose(q,np.array([.8,.21,0.,0.])/1.01)
    for raw in [[1.,0.,0.,0.],[.9,.05,.1,.1],[.85,.1,.1,-.05],
                [.9,.1,None,0.],[.9,np.nan,.1,0.]]:
        np.testing.assert_array_equal(read_profile(raw,4,1.),[1.,0.,0.,0.])
    with pytest.raises(ValueError):
        read_profile([.6,.4],4,1.)


def example():
    a = np.array([[.9,.1,0.,0.],[.9,0.,.1,0.]])
    b = np.array([[.8,0.,.2,0.,0.],[.7,0.,0.,.3,0.]])
    x = np.column_stack((a,b,[.8,.9]))
    g = np.array([[.8,.1,.1,0.,0.,0.],[1.,0.,0.,0.,0.,0.]])
    p = np.array([[.6,0.,0.,.4],[1.,0.,0.,0.]])
    o = np.array([[.9,.1,0.,0.,0.],[1.,0.,0.,0.,0.]])
    h = np.array([[.7,.3,0.,0.,0.,0.],[.9,0.,.1,0.,0.,0.]])
    return x,np.array([False,True]),g,(p,o,h)


def test_weighted_pair_includes_both_fallback_directions_and_equal_shapes():
    x,k,g,(p,o,h) = example()
    merged = combine(x[:,:4],p)
    np.testing.assert_allclose(merged[0],[.75,.05,0.,.20])
    np.testing.assert_array_equal(merged[1],x[1,:4])
    np.testing.assert_array_equal(combine(g,h)[1],h[1])
    np.testing.assert_array_equal(combine(g,g)[1],g[1])
    np.testing.assert_allclose(combine(x[:,:4],p,equal=True)[0],[.75,.125,0.,.125])
    np.testing.assert_allclose(combine(g,h,weight=1.),h)


def test_retention_and_templates_independent_of_measurement_removal():
    x,k,g,extra = example()
    base,padded = panel(x,k,g,extra,enabled=(False,)*3)
    np.testing.assert_allclose(base,design(x,k,g))
    assert base.shape==(2,33) and padded.shape==(2,3,6)
    np.testing.assert_allclose(padded[0,-1],[.5,.5,0.,0.,0.,0.])
    np.testing.assert_allclose(padded[1,-1],carbon_map(joint(x)).sum(2)[1])
    full,profiles = panel(x,k,g,extra)
    np.testing.assert_array_equal(full[:,9],x[:,9])
    np.testing.assert_allclose(profiles[1,-1],[0.,1.,0.,0.,0.,0.])
    options = controls(x,k,g,extra)
    assert options['expanded'][0].shape==(2,66)
    assert options['removed'][0].shape==(2,33)
    np.testing.assert_allclose(options['removed'][1],padded)
    assert len(options)==19  # The permutation is fold-specific.
    for z,basis,scale,weighted in options.values():
        np.testing.assert_allclose(basis.sum(2),1.)
        assert np.isfinite(z).all() and np.min(z)>=0


def test_shuffle_preserves_complete_packet_and_respects_blocks():
    k = np.arange(60)%2==0
    held = np.arange(60)<20
    i = np.arange(len(held))
    first,second,third = shuffle((i,i**2,i**3),k,held)
    assert not np.array_equal(first,i)
    np.testing.assert_array_equal(k[first],k)
    np.testing.assert_array_equal(held[first],held)
    np.testing.assert_array_equal(second,first**2)
    np.testing.assert_array_equal(third,first**3)
    np.testing.assert_array_equal(np.sort(first),i)
