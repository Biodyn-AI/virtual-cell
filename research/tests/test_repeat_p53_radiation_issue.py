import numpy as np
from repeat_p53_radiation_issue import ode_bank


def test_preissue_scale_transfers_an_individual_subpopulation():
    clocks = np.arange(1441.)
    curves = np.stack([np.log10(200+((clocks/100+i)%20)**2) for i in range(10)])
    weights = np.arange(1,11)
    times = np.arange(360,1081,40)
    earlier = np.stack([15+2*10**curves[2,times], np.full(19,77.)])
    bank = ode_bank(earlier,curves,weights,0)
    expected = 15+2*10**curves[2,1200]
    assert np.isclose(bank["ode_affine_c"][0],expected)
    assert np.isclose(bank["ode_nearest_affine"][0],expected)
    assert np.allclose(bank["ode_affine_population"][1],77.)
    assert np.isclose(bank["ode_native_population"][0],10**np.average(curves[:,1200],weights=weights))
    assert len(bank)==24
