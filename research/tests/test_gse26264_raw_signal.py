import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_gse26264_raw_signal import quantile_normalize


def test_tied_values_share_the_mean_reference_at_their_ranks():
    matrix = np.array([[1., 3.], [2., 1.], [2., 2.]])
    expected = np.array([[1., 2.5], [2.25, 1.], [2.25, 2.]])
    np.testing.assert_allclose(quantile_normalize(matrix), expected)
