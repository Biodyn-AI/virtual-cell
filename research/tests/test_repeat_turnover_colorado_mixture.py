import numpy as np
import pytest
from repeat_turnover_colorado_mixture import estimates, responses


def test_pure_standards_and_direct_inverse_restore_three_known_proportions():
    predicted = np.array([0.3, 0.6])
    ref = np.array([0.7, 0.51])
    full = ref * (1 - predicted)
    for mix in (0.25, 0.5, 0.875):
        out = estimates(
            ref * (1 - mix * predicted), ref, responses(ref, full, predicted)
        )
        for method in ("sequence", "pure_standard", "half_blend"):
            np.testing.assert_allclose(out[method], 1 - mix)


def test_wrong_sign_or_missing_pure_measurement_uses_sequence_law():
    expected = np.array([0.3, 0.4, 0.8])
    amplitudes = responses(
        np.array([0.4, 0.7, 0.25]), np.array([0.7, np.nan, 0.001]), expected
    )
    np.testing.assert_array_equal(amplitudes["pure_standard"], expected)


def test_timecourse_secondary_uses_exact_unmodified_precursor_charge_and_falls_back():
    from repeat_turnover_colorado_standard_sensitivity import apply_standards

    pair = {
        "gene": np.array(["A", "A", "B"]),
        "sequence": np.array(["AAAK", "AAAK", "VVVK"]),
        "charge": np.array([2, 3, 2]),
        "baseline_m0": np.full(3, 0.6),
        "timed_m0": np.full(3, 0.5),
        "old": np.array([0.5, 0.51, 0.52]),
    }
    calibration = {
        "sequence": np.array(["AAAK", "VVVM[15.99]K"]),
        "charge": np.array([2, 2]),
        "expected": np.array([0.3, 0.3]),
        "pure_standard": np.array([0.45, 0.5]),
        "half_blend": np.array([0.375, 0.4]),
    }
    out = apply_standards(pair, calibration)
    assert out["matched"].tolist() == [True, False, False]
    np.testing.assert_allclose(
        out["pure_old"], [1 - (1 - 0.5 / 0.6) / 0.45, 0.51, 0.52]
    )


def test_saved_calibrator_preserves_peptide_identity_and_response_amplitude():
    from repeat_turnover_colorado_mixture import standard_payload

    names = np.array(["AM[15.99]K", "AMK"], dtype=object)
    zero = np.array([0.6, 0.6])
    full = np.array([0.45, 0.4])
    expected = np.array([0.39, 0.41])
    table = standard_payload(names, np.array([2, 2]), zero, full, expected)
    assert table["sequence"].dtype.kind == "U"
    np.testing.assert_array_equal(table["sequence"], names)
    np.testing.assert_allclose(table["expected"], expected)
    np.testing.assert_allclose(table["pure_standard"], 1 - full / zero)


def test_cross_series_repeat_reports_observed_pair_and_strict_matched_subsets():
    from repeat_turnover_colorado_standard_sensitivity import agreement

    q = np.array([[0.2, 0.3], [0.6, 0.6], [0.4, np.nan]])
    the = {
        "original_bounded": q,
        "pure_bounded": q,
        "half_bounded": q,
        "matched": np.array([[2, 2], [0, 1], [9, 9]]),
    }
    r = agreement(the)
    assert r["all_observed_pairs"]["genes"] == 2
    assert r["standard_in_both_series"]["genes"] == 1
    assert r["two_standard_backbones_in_both"]["original_bounded"][
        "mean_absolute_difference"
    ] == pytest.approx(0.1)
