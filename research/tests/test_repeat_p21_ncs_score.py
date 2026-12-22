import numpy as np
from repeat_p21_ncs_score import site_scale, paired_contrast


def test_scale_floor_uses_the_group_of_preparations():
    a = np.array([[10.,10.,10.],[0.,1.,2.]])
    b = np.array([[0.,10.,20.]])
    widths, floor = site_scale([a,b])
    np.testing.assert_allclose(widths[0], [.88,1.6])
    assert np.isclose(floor,.88)


def test_paired_contrast_preserves_physical_group_pairs():
    g=np.array([[4.,5.],[10.,8.]])
    q=paired_contrast(g,["native","ablation"],"native","ablation")
    assert q["gain"] == -.5 and q["group_gains"]==[1,-2]
    np.testing.assert_allclose(q["paired_95"],[-1.8875,.8875])
