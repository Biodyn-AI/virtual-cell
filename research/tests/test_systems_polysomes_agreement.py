"""Agreement of donor predictions with a separate recipient experiment."""
import numpy as np
import pytest
from scipy.stats import rankdata, spearmanr

from scripts import systems_polysomes_agreement as agree


def test_draws_match_literal_midrank_correlations():
    chrom = np.array([0, 0, 1, 1, 1, 2, 2, 2])
    x = np.array([2., 2., 1., 7., 8., 4., 9., 7.])
    y = np.array([4., 3., 1., 2., 2., 0., 4., 1.])
    weights = agree.resample(3, 10)
    r = agree.correlation(x, y, chrom, weights)
    assert r[0] == pytest.approx(spearmanr(x, y).statistic)
    assert weights.shape == (14, 3)
    np.testing.assert_array_equal(weights[1:4], 1-np.eye(3))
    for j, w in enumerate(weights):
        idx = np.repeat(np.arange(len(y)), w[chrom].astype(int))
        a, b = rankdata(x)[idx], rankdata(y)[idx]
        if np.ptp(a) and np.ptp(b):
            assert r[j] == pytest.approx(np.corrcoef(a, b)[0, 1])
        else:
            assert np.isnan(r[j])
    assert np.isnan(agree.correlation(np.ones_like(x), y, chrom, weights)).all()


def test_loss_is_raw_and_gene_weighted():
    chrom = np.array([0, 0, 1, 2, 2, 2])
    x = np.arange(6.)
    y = np.array([1., 3., 2., 4., 3., 5.])
    w = agree.resample(3, 50)
    mae = agree.error(x, y, chrom, w)
    for k, weights in enumerate(w):
        assert mae[k] == pytest.approx(np.average(abs(x-y), weights=weights[chrom]))
    description = agree.describe(mae, 3)
    assert description['estimate'] == pytest.approx(mae[0])
    assert description['omissions'] == pytest.approx(mae[1:4])
    np.testing.assert_allclose(description['interval_97_5'], np.quantile(mae[4:], [.0125,.9875]))


def test_site_identity_enforced_and_mismatches_fail():
    a = dict(site='Trento', genes=np.array(['a','b','c']), chromosome=np.array(['1','2','3']))
    with pytest.raises(ValueError):
        agree.align(a, a)
    b = dict(a, site='Brown')
    agree.align(a, b)
    for key in ('genes', 'chromosome'):
        with pytest.raises(ValueError):
            agree.align(a, dict(b, **{key:b[key][::-1]}))


def test_per_gene_average_agrees_with_held_contrasts():
    rng = np.random.default_rng(761)
    levels = rng.normal(size=(12, 4))
    y = np.column_stack([np.delete(levels, i, 1).mean(1) for i in range(4)])
    np.testing.assert_allclose(agree.average(y, levels), levels.mean(1))
    with pytest.raises(ValueError):
        agree.average(y, levels+2)


def test_constant_intervals_are_undefined():
    report = agree.describe(np.full(30, np.nan), 4)
    assert report['estimate'] is None and report['interval_95'] is None
    assert report['undefined'] == 25
