import numpy as np
import pytest
from scripts.repeat_percentile_locality import smooth, locality


def test_smoothing_matches_explicit_cell_loops():
    rng = np.random.default_rng(42)
    q = rng.normal(size=(4,12))
    r = rng.normal(size=(7,12))
    y = rng.normal(size=(7,6))
    predicted = smooth(q,r,y)
    assert predicted.shape == (4,6,6)
    for k, subset in enumerate([slice(6),slice(6,None),slice(None)]):
        for j,h in enumerate([.5,2.]):
            for i,cell in enumerate(q):
                w = np.array([np.exp(-np.mean((cell[subset]-row[subset])**2)/h) for row in r])
                value = w @ y/(16+w.sum())
                np.testing.assert_allclose(predicted[i,:,2*k+j], value, atol=1e-14)


def example():
    rng = np.random.default_rng(172)
    return (rng.poisson(1,(3,128,6)), rng.uniform(size=(3,4,128,6)),
            [(rng.poisson(1,(n,6)), rng.uniform(size=(n,6)), rng.uniform(size=(n,6)))
             for n in (10,12,14)])


def test_separate_own_from_other_people():
    x, held, q = example()
    active, shuffled = locality(x,held,q)
    assert active[1].shape == (12,6,12)
    np.testing.assert_allclose(active[1].mean(0),0.,atol=1e-14)
    assert not np.array_equal(active[1],shuffled[1])
    held[1,3] = 0.
    alt, _ = locality(x,held,q)
    np.testing.assert_array_equal(active[1][:,:,6:],alt[1][:,:,6:])
    np.testing.assert_array_equal(active[2][:,:,:6],alt[2][:,:,:6])
    assert not np.array_equal(active[1][:,:,:6],alt[1][:,:,:6])


def test_reject_incomplete_held_bank():
    x, held, q = example()
    with pytest.raises(ValueError):
        locality(x,held[:,:3],q)
