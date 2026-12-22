from pathlib import Path
import runpy

import pytest


helpers = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                             "scripts/score_dusp6_rna_chase_spikes.py"))


def test_independent_library_depth_and_spike_dose_cancel():
    # The second time has tenfold sequencing depth and a quarter spike dose.
    fractions, per_rep = helpers["fractions"]([2, 4, 10, 20, 10, 20],
                                              [4, 8, 10, 20, 10, 20],
                                              [1, 1, .25, .25, .25, .25])
    assert fractions == [1, .5, .5] and per_rep == [1, 1, .5, .5, .5, .5]


def test_zero_spike_is_unscorable():
    with pytest.raises(ValueError):
        helpers["fractions"]([1]*6, [0, 1, 1, 1, 1, 1], [1]*6)


def test_printed_rpkm_rounding_is_allowed_only_within_its_rounding_interval():
    assert helpers["depth_matches"](27.00000, 1000, 0.99999, 27_000_250)
    assert not helpers["depth_matches"](27.00000, 1000, 0.99999, 26_000_000)
