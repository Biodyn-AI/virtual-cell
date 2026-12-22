import numpy as np
from repeat_p53_shape import feature_sets


def test_shape_inputs_are_finite_on_short_and_flat_histories():
    values=np.tile(np.arange(16.),(8,1));values[1,:]=4
    with np.errstate(all="raise"):
        for n in (6,9,16):
            groups=np.repeat(["a","b"],4)
            matrix=feature_sets(values[:,:n],groups)
            assert all(len(x)==8 and np.isfinite(x).all() for x in matrix.values())
            assert matrix["phase"].shape[1]>matrix["shape"].shape[1]>matrix["basic"].shape[1]
