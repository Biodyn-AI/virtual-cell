from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_tgfb_smad_rna import normalize_counts, paired_summary


def test_size_factors_remove_library_depth_and_keep_true_ratio():
    counts = np.array([[100, 200], [50, 100], [40, 160], [0, 10]])
    normalized, factors = normalize_counts(counts, "median_ratio")
    assert np.isclose(factors[1] / factors[0], 2)
    assert np.isclose(normalized[0, 1], normalized[0, 0])
    assert np.isclose(normalized[2, 1] / normalized[2, 0], 2)


def test_equal_clock_weight_with_partial_extra_block():
    observed = {180: [1.], 1440: [-1., -1., -1.]}
    prediction = {180: 1., 1440: -1.}
    assert paired_summary(observed, prediction)['mae'] == 0.
    assert paired_summary(observed, {180: 0., 1440: 0.})['mae'] == 1.
    with pytest.raises(ValueError):
        paired_summary(observed, {180: 1.})
