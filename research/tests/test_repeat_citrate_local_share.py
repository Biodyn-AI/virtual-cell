import numpy as np

from scripts.repeat_citrate_local_share import local, replace_training


def test_replacement_is_local_and_excludes_held_donor():
    donors = np.repeat(np.arange(6), 2)
    zero = np.linspace(.80, .96, len(donors))
    z = np.column_stack((zero, donors, zero))
    held = donors==2
    new = replace_training(z, zero, donors, held)
    np.testing.assert_array_equal(new[:,0], z[:,0])
    np.testing.assert_array_equal(new[held], z[held])
    assert np.all(new[~held,1]!=donors[~held]) and 2 not in new[~held,1]
    assert set(new[~held,1]) == set(donors[~held])


def test_nested_tuning_excludes_the_whole_donor():
    rng = np.random.default_rng(128)
    donors = np.repeat(np.arange(10), 2)
    held = donors==5
    basis = rng.dirichlet(np.ones(6),size=(len(donors),2))*.2
    basis = np.concatenate((np.full((len(donors),2,1), .8),basis),axis=2)
    basis[:,:,0] = .8
    z = rng.normal(size=(len(donors),3))
    y = basis.mean(1)
    for mode in ('full','matched','lactate','constant'):
        p,s,penalty,curve = local(z,basis,y,donors,held,mode)
        masked=y.copy()
        masked[held]=np.nan
        again = local(z,basis,masked,donors,held,mode)
        np.testing.assert_array_equal(p,again[0])
        np.testing.assert_array_equal(s,again[1])
        np.testing.assert_allclose(s,.5,atol=1.e-5)
        assert (penalty,curve)==again[2:]
