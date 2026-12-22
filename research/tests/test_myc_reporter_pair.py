import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_myc_reporter_pair import pair_discrepancy


def test_fit_uses_occupied_channels_and_checks_empty_measurements():
    first = np.array([2.0, 4.0, 9.0, 32.0, 14.0, 10.0])
    second = np.array([11.0, 17.0, 5.0, 18.0, 15.0, 40.0])
    occupied = np.array([True, True, True, True, False, False])
    deposited = 17 * first**0.31 * second**0.69
    fit = pair_discrepancy(first, second, deposited, occupied, fit_weight=True)
    assert abs(fit["weight_first"] - 0.31) < 1e-12
    assert fit["max_relative_error"] < 1e-12
    assert pair_discrepancy(first, second, deposited, occupied, fit_weight=False)["max_relative_error"] > 0.01
    deposited[-1] *= 1.5
    check = pair_discrepancy(first, second, deposited, occupied, fit_weight=True)
    assert abs(check["weight_first"] - 0.31) < 1e-12
    assert check["max_relative_error"] > 0.3


def test_reject_missing_evidence_degenerate_contrasts_and_single_scan_solutions():
    first = np.array([2.0, 1.0, 3.0, 5.0])
    second = np.array([1.0, 3.0, 7.0, 4.0])
    occupied = np.array([True, True, True, False])
    assert pair_discrepancy(first, second, first * 8, occupied, fit_weight=True) is None
    assert pair_discrepancy(first, first * 2, first, occupied, fit_weight=True) is None
    bad = second.copy()
    bad[-1] = 0
    assert pair_discrepancy(first, bad, first, occupied, fit_weight=False) is None
    absent = first.copy()
    absent[-1] = np.nan
    assert pair_discrepancy(first, bad, absent, occupied, fit_weight=False) is not None


def test_pair_report_names_the_acquisitions_and_rejects_wrong_channel_maps():
    from audit_myc_reporter_pair import evaluate

    first = np.array([2.0, 4.0, 8.0, 33.0, 22.0, 7.0])
    second = np.array([3.0, 13.0, 7.0, 14.0, 9.0, 44.0])
    occupied = np.array([True, True, True, True, False, False])
    source = 19 * np.sqrt(first * second)
    pairs = evaluate([{"key": [1, 32], "raw": first}, {"key": [4, 13], "raw": second}], source, occupied)
    for score in pairs.values():
        assert score["measurable_pairs"] == 1
        assert [(r["first"], r["second"]) for r in score["matches"]] == [([1, 32], [4, 13])]
        assert score["incorrect_maps_matched"] == 0
