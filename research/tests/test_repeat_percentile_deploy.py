"""Prediction-only interface for the study 323 calibration."""
import numpy as np
import pytest

from scripts.repeat_percentile_cell_weights import BASE
from scripts.repeat_percentile_deploy import estimate, train
from scripts.repeat_percentile_projection import project


def packet(seed, size=6):
    rng = np.random.default_rng(seed)
    return dict(x=rng.poisson(2, (128,6)), y=rng.poisson(1, (128,6)), query=rng.poisson(4, (size,6)),
                ids=np.arange(size), ref=np.arange(128)+size, forecasts=rng.random((71,size,6)),
                labels=np.array(BASE), held=rng.random((2,128,6)))


def test_simple_basis_and_no_cell_reordering():
    one, two = packet(1), packet(2, 8)
    w = np.zeros(193)
    w[4] = 1.
    first, second = estimate([one,two], w)
    for rec, pred in [(one,first), (two,second)]:
        np.testing.assert_allclose(pred, project(rec['forecasts'][4]))
    w[4] = .8
    with pytest.raises(ValueError):
        estimate([one,two], w)


def test_reject_leakage_and_swapped_inputs():
    w = np.r_[1., np.zeros(192)]
    for key, value in [('answer', 1), ('labels', np.array(BASE[::-1])),
                       ('ids', np.arange(6)+1), ('held', np.zeros((4, 128, 6))),
                       ('query', np.zeros((6,6),int))]:
        with pytest.raises(ValueError):
            estimate([{**packet(3),key:value},packet(4)], w)


def test_balanced_fit_matches_kkt_system():
    rng = np.random.default_rng(42)
    grams = []
    for _ in range(6):
        x = rng.normal(size=(220,193))
        grams.append(x.T@x/len(x))
    penalty = np.diag(np.r_[np.full(71, 1.e-6), np.full(122, 1.e-4)])
    z = np.r_[np.ones(71), np.zeros(122)][:,None]
    matrix = np.block([[np.mean(grams,axis=0)+penalty, z], [z.T, np.zeros((1,1))]])
    w = np.linalg.solve(matrix, np.r_[np.zeros(193), 1.])[:-1]
    np.testing.assert_allclose(train(dict(enumerate(grams))), w, atol=1e-11, rtol=0.)
