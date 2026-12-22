"""Cross-laboratory scale estimates require only dosing-free reference pairs."""
import numpy as np
import pytest
from scipy.special import ndtri

from scripts import systems_polysomes_scale as study
from vhcell.systems_field import build_field


def test_scale_matches_pair_enumeration():
    rng = np.random.default_rng(762)
    x = rng.normal(size=(28,4,2))
    g = np.arange(len(x)) % 4
    local = study.scale(x, g)
    for k in range(4):
        gap = x[g != k, :, 1]-x[g != k, :, 0]
        residuals = []
        for i in range(4):
            for j in range(i):
                d = gap[:,i]-gap[:,j]
                residuals.extend(abs(d-np.median(d)))
        np.testing.assert_allclose(local[g==k], np.median(residuals)/ndtri(.75)/2.)
    x[g==2] *= 10000.
    np.testing.assert_array_equal(study.scale(x, g)[g==2], local[g==2])
    with pytest.raises(ValueError):
        study.scale(np.stack((x, x), axis=2), g)
    with pytest.raises(ValueError):
        study.scale(x*0, g)


def test_normal_rank_ties_and_constant():
    np.testing.assert_array_equal(study.normal_scores(np.ones(6)), np.zeros(6))
    np.testing.assert_allclose(study.normal_scores(np.array([2., 2., 4., 1.])),
                               ndtri([.5, .5, .875, .125]))


def test_scope_and_order():
    n = 12
    x = np.arange(n, dtype=float)
    raw = {'integrated':x, '688.zero':x*0, **{str(i):x+i for i in range(144)}}
    a = dict(site='Trento', forecasts=raw, y=x+1)
    b = study.forecasts(a, 'Brown', np.full(n, 2.), np.full(n, 5.))
    assert len(b) == 304
    np.testing.assert_allclose(b[study.MODEL], study.normal_scores(x))
    np.testing.assert_allclose(b['ratio'], 2.5*x)
    np.testing.assert_array_equal(b['mapped.688.zero'], np.zeros(n))
    with pytest.raises(ValueError):
        study.forecasts(a, 'Trento', np.ones(n), np.ones(n))


def test_pruning_matches_all_members_in_every_draw_and_omission():
    names, spec = build_field([study.MODEL, 'other', 'last', 'tie'])
    totals = np.random.default_rng(762).random((4,len(spec)))
    totals[:,7] = totals[:,3]
    counts = np.arange(1, 5)
    w = study.resample(4, 192)
    idx = np.array([3,5,7,9,10,12,16,19,21])
    totals[:,12] = totals[:,19]+1.
    loss, winner, retained = study.minimum(totals, counts, w, idx)
    direct = (w @ totals[:,idx])/(w @ counts)[:, None]
    np.testing.assert_allclose(loss, direct.min(1))
    assert winner == idx[direct[0].argmin()] and retained < len(idx)
