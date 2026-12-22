import numpy as np
import pytest
from scripts.repeat_citrate_fragments import representations, regress


def examples():
    rng = np.random.default_rng(42)
    donors = np.array([4,3,7,4,3,7,7,2])
    z = rng.random((len(donors),19))
    y = rng.dirichlet(np.ones(6),len(donors))
    return donors,z,y


def test_recover_exact_square_root_means_and_signed_deviations():
    d,x,_ = examples()
    out = representations(x,d)
    centers, residuals = np.split(np.sqrt(out['fragments']),2,axis=1)
    np.testing.assert_allclose(centers+residuals-1,np.sqrt(x))
    for k in set(d):
        np.testing.assert_allclose(centers[d==k],np.broadcast_to(np.sqrt(x[d==k]).mean(0),centers[d==k].shape))
        np.testing.assert_allclose((residuals[d==k]-1).mean(0),0.,atol=1.e-14)
        np.testing.assert_allclose(np.sort(out['fragment_shuffle'][d==k],axis=0),
                                   np.sort(out['fragments'][d==k],axis=0))
    np.testing.assert_array_equal(residuals[-1],1.)
    assert not np.array_equal(out['fragments'],out['fragment_shuffle'])


def test_other_donors_cannot_change_a_persons_features():
    d,x,_ = examples()
    old = representations(x,d)
    x[d!=3] = 0.
    for k,p in representations(x,d).items():
        np.testing.assert_array_equal(p[d==3],old[k][d==3])
    with pytest.raises(ValueError):
        representations(-x,d)


def test_regressions_never_use_the_held_donor_or_split_a_donor():
    d,x,y = examples()
    held = d==7
    mass = np.full(len(d),.1)
    y[held] = np.nan
    predictions = regress(x,y,mass,d,held,trees=3)
    y[held] = 9999.
    for k,p in regress(x,y,mass,d,held,trees=3).items():
        np.testing.assert_array_equal(p,predictions[k])
        np.testing.assert_allclose(p.sum(1),1.)
        assert p.min()>=0 and p.shape==(3,6)
    held[2] = False
    with pytest.raises(ValueError):
        regress(x,y,mass,d,held,trees=3)
