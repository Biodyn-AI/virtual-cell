import numpy as np
from repeat_turnover_16h_atlas115_measure import integrate_pairs, riana_pairs


def test_native_riana_center_uses_reported_isotope_units_and_tolerance_halfwidth():
    keys=[('G','AAK',2,500.,504.0071),('G','AAR',3,500.,503.33609)]
    pair=riana_pairs(keys)
    np.testing.assert_allclose(pair,[[500,504.004],[500,503.3366666666666]])
    spectrum=np.array([499.99,500,504.004,504.012])
    values=np.array([30.,10.,10.,20.])
    curves=[(t,spectrum,values) for t in (0,1,2)]
    area,n=integrate_pairs(np.array([0]),np.array([2]),pair[:1],curves,12.5)
    np.testing.assert_equal(area,[[20.,20.]])
    np.testing.assert_equal(n,[3])
