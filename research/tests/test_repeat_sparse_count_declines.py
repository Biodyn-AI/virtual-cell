import numpy as np
from repeat_sparse_count_declines import decline_summary


def test_threshold_includes_exact_boundary_and_accounts_for_false_alarms():
    truth = np.log2([0.5, 0.9, 0.4])
    forecast = np.log2([0.5, 0.4, 0.7])
    v = decline_summary(truth, forecast, 0.50)
    assert (v["n"], v["true_positive"], v["false_positive"], v["false_negative"]) == (
        3,
        1,
        1,
        1,
    )
    assert v["precision"] == v["recall"] == 0.5
    assert np.isclose(v["mean_signed_error_on_declines"], np.log2(0.7 / 0.4) / 2)


def test_empty_diagnostic_stratum_does_not_invent_zero_precision():
    v = decline_summary(np.array([]), np.array([]), 0.75)
    assert v["n"] == 0 and v["precision"] is None and v["recall"] is None


def test_partial_support_excludes_missing_forecast_from_both_counts():
    v = decline_summary(np.log2([0.4, 0.4]), np.array([np.nan, -2.0]), 0.5)
    assert v["n"] == 1 and v["eligible_held_groups"] == 2 and v["actual_declines"] == 1
