from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_paired_summary_uses_the_same_wells_and_timepoint():
    from lfct_closed_ablation import paired

    actual = np.array([[1.,2.],[2.,4.],[3.,6.]])
    primary = actual.copy()
    alternative = actual * np.array([[2.,4.],[2.,4.],[2.,4.]])
    comparison = paired(actual, primary, alternative)
    assert comparison['mean_late_log2_gain'] == 2.
    assert comparison['mean_all_log2_gain'] == 1.5
    assert comparison['late_gain_interval'] == [2.,2.]
    assert comparison['better_wells'] == 3
