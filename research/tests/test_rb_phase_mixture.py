import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rb_phase_mixture import reweighted_median, valid_dna_pairs


def test_identity_mix_reconstructs_even_sample_median():
    value, missing = reweighted_median([9, 1, 2, 7], [1, 0, 0, 1], [0.5, 0.5, 0])
    assert value == pytest.approx(4.5)
    assert missing == 0


def test_phase_shift_moves_median_and_absent_phase_is_reported():
    values, bands = [1, 1, 10, 10], [0, 0, 1, 1]
    assert reweighted_median(values, bands, [0., 1., 0.]) == (10., 0.)
    value, missing = reweighted_median(values, bands, [0., .1, .9])
    assert missing == pytest.approx(.9)
    assert 1 <= value <= 10
    with pytest.raises(ValueError):
        reweighted_median(values, bands, [0, -.1, 1.1])


def test_zero_signal_is_observed_and_zero_dna_cannot_define_a_phase():
    pairs = np.array([[30., 0.], [0., 20.], [30., np.nan]])
    assert valid_dna_pairs(pairs).tolist() == [[30., 0.]]


def test_median_hits_the_support_when_most_mass_is_at_one_observation():
    value, missing = reweighted_median([1., 10.], [0, 1], [.8, .2, 0.])
    assert value == 1.
    assert missing == 0
