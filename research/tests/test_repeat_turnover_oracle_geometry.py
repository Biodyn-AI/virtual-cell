import numpy as np

from repeat_turnover_oracle_geometry import sharp_bound


def test_dual_certificate_recovers_known_positive_floor_and_global_mixture():
    forecast=np.array([[0., 1.], [1., 0.], [0., 1.]])
    actual=np.array([.25,.75,.75])
    report=sharp_bound(forecast,actual,['a','b'])
    assert abs(report['global_lower_bound']-1/6)<1e-10
    assert 0<=report['primal_dual_gap']<1e-10
    assert report['row_specific_oracle']==0
    np.testing.assert_allclose([report['weights']['a'],report['weights']['b']],[.75,.25])
