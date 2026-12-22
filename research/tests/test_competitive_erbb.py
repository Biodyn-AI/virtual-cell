import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from competitive_erbb import common_scale, mixture_weights


def test_shared_peak_preserves_ligand_contrast_and_controls():
    response = common_scale([[3, 7, 5], [9, 11, 8]])
    np.testing.assert_allclose(response, [[0, 1, .5], [0, .5, -.25]])
    np.testing.assert_array_equal(common_scale([[2, 2], [4, 4]]), np.zeros((2, 2)))


def test_weights_choose_source_errors_only_and_tie_favors_simple_model():
    truth = np.ones((3, 2))
    np.testing.assert_allclose(mixture_weights([truth, -truth], truth), [1, 0])
    np.testing.assert_allclose(mixture_weights([truth, truth], truth), [1, 0])
    with pytest.raises(ValueError):
        mixture_weights([truth, truth * np.nan], truth)


def test_transcription_filter_is_causal_and_stays_zero_before_stimulus():
    from competitive_erbb_rna import filter_signal
    signal = np.array([0., 0., 0., 2., 2.])
    filtered = filter_signal(signal)
    np.testing.assert_array_equal(filtered[:3], np.zeros((3, 2)))
    assert 0 < filtered[3, 1] < filtered[3, 0] < filtered[4, 0] < 2


def test_calibrating_negative_kinase_amplitude_returns_zero():
    from competitive_erbb_single import fit_amplitude
    assert fit_amplitude([0, 1, 2], [0, -1, -2]) == 0
    assert fit_amplitude([0, 1, 2], [0, 2, 4]) == 2
    assert fit_amplitude([0, 1, 2], [0, 2, 4], noise=5.) == 1
