from pathlib import Path
import sys

import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_anchored_fixed_half_response_excludes_endpoints_and_respects_count_scale():
    from growth_dose_evidence_audit import evaluate

    # At its half-dose the underlying activation is half the unbounded asymptote.
    dose = np.array([0., 1.3, 3.9])
    raw = evaluate(dose, [10., 30., 40.], "raw")
    assert raw["richter_1300pg"]["mae"] == pytest.approx(0)
    log = evaluate(dose, [1., 4., 8.], "log")
    assert log["richter_1300pg"]["mae"] == pytest.approx(0)
    assert raw["richter_direct"]["predictions"][::2] == pytest.approx([10., 40.])


def test_reported_egf_half_saturation_is_converted_from_ng_to_pg():
    from growth_dose_evidence_audit import build

    record = build(ROOT / "results")
    assert len(record["Albeck_pRb"]["richter_1300pg"]["predictions"]) == 11
    assert record["Albeck_pRb"]["albeck_50pg"]["mae"] < 4
    assert "Gross_HGF_raw" not in record


def test_transferred_donor_shape_cannot_refit_to_intermediate_receiver_measurements():
    from growth_dose_evidence_audit import transfer

    donor_dose, donor = [0., 1., 2., 20.], [5., 12., 16., 40.]
    receiver_dose = [0., .5, 2., 20.]
    for fit in (False, True):
        first = transfer(donor_dose, donor, receiver_dose, [5., 22., 65., 71.], fit)
        changed = transfer(donor_dose, donor, receiver_dose, [5., 66., 11., 71.], fit)
        assert first["predictions"] == changed["predictions"]
        assert first["mae"] != changed["mae"]
