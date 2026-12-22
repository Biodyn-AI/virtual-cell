import numpy as np
from repeat_drug_aml_assay import allowed_slots, viable_values


def test_only_calibration_patient_has_center_exposed_during_training():
    assert allowed_slots(False, False) == [0, 1, 3, 4]
    assert allowed_slots(True, False) == [0, 1, 2, 3, 4]
    assert allowed_slots(False, True) == [2]
    assert allowed_slots(True, True) == []


def test_native_percentages_preserve_outliers_and_median_replication():
    result = viable_values([["120", "110"], ["-3"], [], ["bad", "NaN"], ["0"]])
    np.testing.assert_allclose(result, [1.15, -0.03, np.nan, np.nan, 0], equal_nan=True)
