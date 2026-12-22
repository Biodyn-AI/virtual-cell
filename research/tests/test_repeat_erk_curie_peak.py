import numpy as np
from repeat_erk_curie_peak import complete_peaks


def test_reports_real_time_of_peak_and_same_endpoint_without_filling_gaps():
    a = np.ones((2, 15))
    a[0, 8] = 1.7
    a[0, 5] = 1.2
    a[1, 10] = np.nan
    ok, delta, ten, minutes = complete_peaks(a, np.ones_like(a))
    assert ok.tolist() == [True, False]
    np.testing.assert_allclose(delta, [0.7])
    np.testing.assert_allclose(ten, [0.2])
    np.testing.assert_array_equal(minutes, [16])
