import numpy as np
from repeat_p21_cambridge_matched_wells import field_sums, well_estimate


def test_well_means_pool_nuclei_and_extrapolate_only_counts_in_sampled_fields():
    # Measured output columns are phospho-RB, integrated DNA and area in square micrometres.
    one = np.array([[8., 20., 2 * 1.3**2]])
    two = np.array([[4., 30., 3 * 1.3**2], [6., 80., 4 * 1.3**2]])
    fields = [field_sums(one), field_sums(two)]
    actual = well_estimate(fields)
    np.testing.assert_allclose(actual, [6., 3 * 1.3**2, 40/3, 6.])
    np.testing.assert_allclose(well_estimate(fields * 2), [6., 3 * 1.3**2, 40/3, 6.])


def test_empty_physical_field_is_included_in_the_count_denominator():
    a = field_sums(np.array([[4., 10., 1.3**2]]))
    empty = field_sums(np.empty((0,3)))
    np.testing.assert_allclose(well_estimate([a, empty]), [2., 1.3**2, 10., 4.])


def test_unavailable_marker_field_preserves_complete_dna_area_and_count_estimates():
    missing = field_sums(np.array([[np.nan,20.,2*1.3**2]]))
    measured = field_sums(np.array([[4.,10.,1.3**2]]))
    estimate = well_estimate([missing,measured,measured,measured])
    np.testing.assert_allclose(estimate[:3],[4.,1.25*1.3**2,10.])
    assert np.isnan(estimate[3])
