from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_tgfb_rna_delay import delayed_activity, pick_variant


def test_delay_preserves_zero_and_slows_onset():
    values = np.array([0., 1., 1., 1.])
    assert np.array_equal(delayed_activity(values, 0, 5), values)
    slowed = delayed_activity(values, 10, 5)
    assert slowed[0] == 0 and 0 < slowed[1] < slowed[2] < slowed[3] < 1


def test_selection_ties_keep_the_original_profile():
    trials = [(60, .25, .3), (0, .5, .3), (0, 1, .3)]
    assert pick_variant(trials) == (0, 1, .3)
