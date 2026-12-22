"""Study 935. Historical calibration diagnostics."""
import numpy as np
import pytest
from scripts import systems_cd4_probability as m


def test_constant_detection_shift_changes_brier_not_rank():
    y = np.array([3,0,1,1])
    rank = np.array([.875,.125,.5,.5])
    d = (y>0).astype(float)
    exact = m.breakdown(y,d,rank)
    assert exact['brier']==exact['detection']==exact['order']==exact['cross']==exact['rank']==0.
    p = np.full(len(y),.6)
    one = m.breakdown(y,p,rank)
    two = m.breakdown(y,p+.15,rank)
    np.testing.assert_allclose(one['brier']-two['brier'],.15**2)
    assert one['rank']==two['rank']==0.
    np.testing.assert_allclose(one['detection'],.75*.25/4)
    np.testing.assert_allclose(one['order']*2,-one['cross'])
    assert m.breakdown(np.zeros(4),np.zeros(4),np.full(4,.5))['rank']==0.
    with pytest.raises(ValueError):
        m.breakdown(y,p*2,rank)


def test_one_missing_cell_does_not_remove_draws():
    rows = [dict(a=.1,b=x) for x in [0.,0.,.3]]
    out = m.stats(rows,0,{'b':['a','b']},(64,))
    np.testing.assert_allclose(out['mean']['b_pct'],0.,atol=1.e-12)
    assert out['omissions']['b_pct'][-1] is None
    assert out['limits']['64']['b_pct'] is None
    assert out['undefined']['64']['b_pct']>0
    assert out['limits']['64']['b']['95'][0]==0.
    assert out['mean']['a']==pytest.approx(.1)


def test_paired_statistics_use_people():
    rows = [dict(a=i*.02,b=i*.03+.001) for i in [3,1,4,8]]
    out = m.stats(rows,2,{'reduction':['a','b']},(101,))
    expected = []
    for sample in np.random.default_rng([866,2,101]).multinomial(4,[.25]*4,101):
        a,b = np.repeat([list(r.values()) for r in rows],sample,axis=0).mean(0)
        expected.append(100*(1-a/b))
    np.testing.assert_allclose(out['limits']['101']['reduction_pct']['family'],
                               np.quantile(expected,[1/240,239/240]))
    np.testing.assert_allclose(out['mean']['reduction_pct'],100*(1-.08/.121))
