import numpy as np
from scripts import protein1076_field as field


def test_reselected_minima_handle_each_omission_and_draw():
    panel = np.array([[.2,.1,.4],[.23,.4,.4],[.29,.19,.4]])
    def exact(x,c):
        return (c@x/3).min(1)
    def rescan(joined,w):
        return (w@(joined[:,:-1]-joined[:,[-1]])).min(1)
    bundle = field.benchmark(panel,['a','b','c'],0,exact,rescan,(31,))
    np.testing.assert_allclose(bundle['omit'],[.26,.145,.215])
    assert len(bundle['draw31'])==31
