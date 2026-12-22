import numpy as np
from scripts import protein1076_diagnostic as d


def test_displaced_control_can_be_anti_aligned_with_its_source():
    y = np.array([.3,.5,.66])
    g = np.array([.2,.5,.8])
    source = g-y
    calibrated = g-.4*source
    m = d.moments(g,calibrated,source,y)
    s = d.describe(m)
    np.testing.assert_allclose(s['cosine'],-1.)
    np.testing.assert_allclose(s['gain_pct'],64.)
    np.testing.assert_allclose(s['gain_pct'],s['linear_pct']-s['cost_pct'])
