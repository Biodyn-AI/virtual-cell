from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_donor_gap_drift_and_donor_low_shape_retain_their_offsets():
    from late_reporter_transfer import candidates

    high = {3: 1, 4: 1, 6: 1, 8: 2}
    # All receiver training clocks have a 0.2 low-dose deficit versus its high curve.
    past = {3: 0.8, 4: 0.8, 6: 0.8}
    dh = {3: 1, 4: 1, 6: 1, 8: 1.5}
    dl = {3: 0.9, 4: 0.9, 6: 0.9, 8: 1.2}
    estimates = candidates(high, past, dh, dl, 8)
    assert estimates["receiver_gap"] == pytest.approx(1.8)
    assert estimates["calibrated_donor_gap"] == pytest.approx(1.6)
    assert estimates["half_gap_drift"] == pytest.approx(1.7)
    assert estimates["donor_low_shape"] == pytest.approx(1.1)
