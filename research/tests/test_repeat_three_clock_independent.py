import numpy as np
from repeat_three_clock_independent import paired


def test_independent_combinatorial_weights_reproduce_ordered_worst_rivals():
    out = paired(np.array([[1.0, 1.0], [0, 3.0], [3.0, 0.0]]), 0, [])
    assert (
        out["replicates"] == 4
        and out["best"] == 1.5
        and out["margin"] == 0.5
        and out["adjusted_lower"] == -1
    )
