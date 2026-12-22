import numpy as np
import pytest

from scripts import systems_cd4_invariant as model


def test_rank_only_invariant_to_strict_marker_specific_changes_and_new_floor():
    rng = np.random.default_rng(72)
    x = rng.integers(0,51,size=(300,6))
    x[:,1] = 0
    transformed = 109.+np.arange(1,7)*x**2
    z = model.features(x,'ordinal')
    assert z.shape==(300,24) and np.isfinite(z).all()
    np.testing.assert_array_equal(z,model.features(transformed,'ordinal'))
    np.testing.assert_array_equal(z[:,13],np.ones(300))
    np.testing.assert_array_equal(z[:,1],np.zeros(300))
    for j in range(6):
        np.testing.assert_allclose(z[:,12+j],(x[:,j,None]==x[:,j]).mean(1))
    net = model.personal.Personal().eval()
    y = rng.normal(size=128)
    np.testing.assert_array_equal(model.personal.infer(net,[(z,y)]),
                                  model.personal.infer(net,[(model.features(transformed,'ordinal'),y)]))


def test_relative_removes_only_the_logged_magnitude():
    x = np.random.default_rng(22).integers(0,120,size=(500,6))
    baseline = model.personal.features(x)
    assert np.abs(baseline[:,12:18]).sum()>0
    baseline[:,12:18] = 0.
    np.testing.assert_array_equal(baseline,model.features(x,'relative'))
    with pytest.raises(ValueError):
        model.features(x,'unknown')


def test_prohibit_held_labels_before_loading():
    train,test = model.previous.split(1)
    with pytest.raises(ValueError):
        model.sources(train+[test[0]],test,'ordinal')
    with pytest.raises(ValueError):
        model.sources(train[:-1],test,'relative')
