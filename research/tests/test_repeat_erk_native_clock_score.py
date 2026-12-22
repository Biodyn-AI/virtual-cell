import numpy as np
from repeat_erk_native_clock_score import compare_blocks


def test_selects_independently_on_each_resampled_block():
    loss = np.array([[1.,0.,4.], [1.,4.,0.]])
    report = compare_blocks(loss, ["a", "b"], ["nominee", "left", "right"], "nominee", 300)
    assert report["rank"] == 1
    assert report["gain"] == 1.
    assert report["strongest"] == ["left","right"]
    assert report["resampled_best_95"] == [-1.,1.]
