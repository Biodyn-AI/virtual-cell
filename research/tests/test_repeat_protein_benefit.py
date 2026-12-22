import numpy as np
import pytest

from scripts.repeat_protein_benefit import compare, summarize


def test_separate_competitor_per_person():
    own = np.array([3., 3., 4.])
    rivals = np.array([[2., 8.], [8., 2.], [5., 5.]])
    report, intervals = compare(own, rivals, draws=128)
    assert report['wins'] == report['at2'] == report['at5'] == 1
    assert report['median'] == pytest.approx(-50)
    assert report['mean_gain'] == pytest.approx(100*(1-10/9))
    assert report['common_median'] == pytest.approx(20)
    assert set(intervals) == {'median','mean_gain','positive_pct','at2_pct','at5_pct'}


def test_margins_include_equality_and_exclude_tie_for_wins():
    out = summarize(np.array([100., 98., 95., 103.]), np.full(4,100.))
    assert out['at2_pct'] == 50 and out['at5_pct'] == 25
    assert out['positive_pct'] == 50 and out['median'] == 1
    assert out['mean_gain'] == 1


def test_paired_draws_and_all_omissions():
    own = np.arange(2., 7.)
    rivals = np.array([[1.,4.], [5.,3.], [9.,6.], [6.,5.], [8.,7.]])
    report, intervals = compare(own, rivals, draws=256)
    closest = rivals.min(1)
    ids = np.random.default_rng(531).integers(5, size=(256,5))
    values = [100*(1-own[row].sum()/closest[row].sum()) for row in ids]
    omitted = [100*(1-np.delete(own,i).sum()/np.delete(closest,i).sum()) for i in range(5)]
    row = intervals['mean_gain']
    assert report['mean_gain'] == row['point']
    np.testing.assert_allclose([row['lo97_5'],row['hi97_5']],np.quantile(values,[.0125,.9875]))
    np.testing.assert_allclose([row['min_omitted'],row['max_omitted']],[min(omitted),max(omitted)])


def test_invalid_losses():
    for value in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError):
            compare(np.ones(2),np.array([[2.,value],[3.,1.]]))
    with pytest.raises(ValueError):
        compare(np.ones(3), np.ones((2,4)))
