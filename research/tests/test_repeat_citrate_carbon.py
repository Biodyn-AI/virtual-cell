from itertools import product

import numpy as np
import pytest

from scripts.repeat_citrate_carbon import (read_glutamate, joint, carbon_map, lift, design)
from scripts.repeat_citrate_condensation import predict_citrate, normalized
from scripts.repeat_citrate_within import CALIBRATION, relative_total


def example():
    rng = np.random.default_rng(397)
    return np.column_stack((rng.dirichlet(np.ones(4),20),rng.dirichlet(np.ones(5),20),
                            rng.uniform(.03,.93,20)))


def test_unit_conversion_and_fallback_for_bad_spectra():
    good = [.91,.02,.03,.03,.01,-.001]
    spectrum,ok = read_glutamate(np.array(good)*100,100)
    assert ok
    np.testing.assert_allclose(spectrum,[.91,.02,.03,.03,.01,0.])
    for bad in ([None]*6,['NA']*6,[np.nan]*6,[.9,.05,.05,-.015,0.,0.],
                [1.,0.,0.,0.,0.,0.],[.6,.01,.01,0.,0.,0.]):
        spectrum,ok = read_glutamate(bad,1.)
        assert not ok
        np.testing.assert_array_equal(spectrum,[1.,0.,0.,0.,0.,0.])


def test_exact_condensation_prior_and_carbon_recovery():
    x = example()
    prior = joint(x)
    model = predict_citrate(CALIBRATION,x,shape_prior=2.,share_prior=.75)
    for count in range(7):
        total = sum(prior[:,i,count-i] for i in range(5) if 0<=count-i<=2)
        np.testing.assert_allclose(total,model[:,count],atol=2.e-15,rtol=0.)
    table = carbon_map(prior)
    np.testing.assert_allclose(table.sum(2),normalized(model[:,1:]),atol=2.e-15,rtol=0.)
    own = table.sum(1)
    np.testing.assert_allclose(lift(table,own),normalized(model[:,1:]),atol=2.e-15,rtol=0.)
    absent = np.zeros_like(own)
    absent[:,0] = 1.
    np.testing.assert_allclose(lift(table,absent),normalized(model[:,1:]),atol=2.e-15,rtol=0.)


def test_explicit_atom_positions_for_both_loss_maps():
    # Weight a pattern by its precursor label counts. The sites within each
    # precursor are exchangeable, but acetyl labels are much more common.
    patterns = list(product((0,1),repeat=6))
    probability = np.array([3.**sum(row[4:]) for row in patterns])
    probability /= probability.sum()
    prior = np.zeros((1,5,3))
    for row,p in zip(patterns,probability,strict=True):
        prior[0,sum(row[:4]),sum(row[4:])] += p
    for positions in (4,6):
        actual = carbon_map(prior,positions=positions)
        direct = np.zeros((6,6))
        for row,p in zip(patterns,probability,strict=True):
            if sum(row):
                for i in range(positions):
                    direct[sum(row)-1,sum(row)-row[i]] += p/positions
        np.testing.assert_allclose(actual[0],direct/direct.sum(),atol=1.e-14,rtol=0.)
    with pytest.raises(ValueError):
        carbon_map(prior,positions=3)


def test_only_zero_or_one_label_can_be_lost_and_no_support_fallback():
    prior = np.zeros((1,5,3))
    prior[0,2,2] = 1.
    table = carbon_map(prior)
    for j in range(1,6):
        g = np.eye(6)[[j]]
        dst = lift(table,g)
        expected = 3 if j in (3,4) else j-1
        np.testing.assert_array_equal(dst,np.eye(6)[[expected]])
    prior[0,2,2] = 0.
    prior[0,1,0] = 1.
    table = carbon_map(prior)
    np.testing.assert_array_equal(lift(table,np.eye(6)[[5]]),[[.25,0.,0.,0.,.75,0.]])


def test_all_covariates_follow_their_specimens():
    x = example()
    role = np.arange(len(x))%2==0
    g = np.random.default_rng(2).dirichlet(np.ones(6),len(x))
    g[3] = np.eye(6)[0]
    z = design(x,role,g)
    np.testing.assert_array_equal(z[:,:19],relative_total(x))
    np.testing.assert_array_equal(z[:,19],role)
    assert z.shape==(len(x),33) and z[3,-1]==0. and z[3,26:].sum()==0.
    np.testing.assert_array_equal(design(x[::-1],role[::-1],g[::-1]),z[::-1])
    with pytest.raises(ValueError):
        design(x,role,g*2)
