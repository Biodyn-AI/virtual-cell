import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rb_time_transfer import register, calibrate_amplitude, error_bounds, consensus_rounds


def test_permuted_channels_recovered_without_using_test_drug():
    rng = np.random.default_rng(3)
    permutation = [3, 2, 0, 5, 4, 1, 6]
    donor = {drug: {str(d): rng.normal(size=7).tolist() for d in range(6)}
             for drug in ("Compound A", "Compound B", "Compound C", "Palbociclib")}
    later = {drug: {d: np.array(v)[permutation].tolist() for d, v in doses.items()}
             for drug, doses in donor.items()}
    # A misleading target curve cannot enter feature matching.
    later["Palbociclib"] = {d: [0] * 7 for d in donor["Palbociclib"]}
    matched = register(donor, later)
    assert matched["best_assignment"] == np.argsort(permutation).tolist()
    assert matched["pRB_round"] == permutation.index(1) + 1
    assert matched["drugs"] == ["Compound A", "Compound B", "Compound C"]
    assert matched["objective"] == pytest.approx(1.0)


def test_receiving_calibration_uses_only_endpoints():
    predicted = np.array([-.1, -.2, -.4, -.6])
    observed = np.array([-.2, -20., 15., -1.2])
    factor, calibrated = calibrate_amplitude(predicted, observed)
    assert factor == pytest.approx(2.)
    assert np.allclose(calibrated, 2 * predicted)
    assert calibrate_amplitude(predicted, observed * 20)[0] == 3.
    with pytest.raises(ValueError):
        calibrate_amplitude([0, -.2, 0], [-1, -1, -1])


def test_bounds_hold_one_round_fixed_across_the_whole_dose_curve():
    # Per-dose channel switching would manufacture artificially perfect fits.
    targets = np.array([[0., 2.], [2., 0.]])
    bounds = error_bounds([0., 0.], [1., 1.], targets)
    assert bounds["min_native_minus_hill"] == bounds["max_native_minus_hill"] == 0.


def test_markers_for_reference_drugs_require_matching_held_drug_registration():
    mapping = {"all": {"pRB_round": 2}, "without_drug": {"A": {"pRB_round": 3}}}
    with pytest.raises(ValueError):
        consensus_rounds({"registration": {"48": mapping}})
