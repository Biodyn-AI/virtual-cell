"""Artificial replicate rotations with disjoint held groups."""
import numpy as np
import pytest
import torch

from vhcell import systems_redistribution_profiles as model


def sample(r):
    rng = np.random.default_rng(42)
    n = 75
    x = rng.normal(size=(n,r,6))
    x[:,:,2] = x[:,:,0]-x[:,:,1]
    total,poly = rng.normal(size=(2,n,r))
    return dict(x=x,indices=np.arange(n),labels=dict(y=poly-total,total=total,poly=poly))


@pytest.mark.parametrize('r',[2,3,4])
def test_predicts_two_gaps_difference_with_no_current_view(r):
    packet = sample(r)
    labels = model.labels(packet)
    np.testing.assert_allclose(labels[:,:,3]-labels[:,:,4],packet['labels']['y'],atol=1.e-14)
    packet['x'][:,0,2] += 100
    np.testing.assert_array_equal(model.labels(packet)[:,0],labels[:,0])


@pytest.mark.parametrize('r',[2,3,4])
def test_training_and_queries_disjoint(r):
    torch.set_num_threads(1)
    rng = np.random.default_rng(1)
    packet = sample(r)
    x = rng.normal(size=(100,7)).astype('f')
    z = rng.normal(size=(100,5)).astype('f')
    starts = rng.normal(size=(100,4)).astype('f')
    mapping = np.arange(100)
    mapping[:75] = mapping[:75][::-1]
    fit = model.fit(packet,(x,z,starts,mapping),seeds=(793,),epochs=1,trees=2)
    query = rng.normal(size=(25,6))
    block = fit(np.arange(75,100),query,0)
    assert list(block)==model.INDIVIDUAL
    assert all(v.shape==(25,) and np.isfinite(v).all() for v in block.values())
    for rows,pair,rotation in [(np.arange(25),query,0),(np.arange(75,100),query,r),
                               (np.arange(75,100),query*np.nan,0)]:
        with pytest.raises(ValueError):
            fit(rows,pair,rotation)


def test_wrong_permutation_and_indices_rejected():
    x = np.arange(200).reshape(100,2).astype('f')
    packet = sample(3)
    with pytest.raises(ValueError):
        model.fit(packet,(x,x,x,np.arange(100)[::-1]))
    packet['indices'][5] = 4
    with pytest.raises(ValueError):
        model.fit(packet,(x,x,x,np.arange(100)))


def test_held_values_cannot_change_training_features():
    rng = np.random.default_rng(20)
    panels = [rng.random((72,n)) for n in (6,4)]
    panels[1][1] = np.nan
    mask = np.arange(72)<60
    stats,order = model.profiles(panels,mask)
    for z in panels:
        z[60:] *= 10000.
    alt,other = model.profiles(panels,mask)
    np.testing.assert_equal(stats[mask],alt[mask])
    np.testing.assert_equal(mask[order],mask)
    np.testing.assert_equal(order[mask],other[mask])
