import numpy as np
from repeat_erk_poststim_february import native_field_clock, linked_measurements


def test_native_clock_uses_actual_dose_time_between_frames():
    assert native_field_clock([4, 17, 30, 43, 61, 89], 1) == [17, 30, 43, 89]
    assert native_field_clock([4, 17, 30, 43, 61, 98], 1) is None


def test_stable_original_ids_survive_duplicate_spatial_coordinates():
    measure, conflicts = linked_measurements([(307, 10, 4, .2), (112, 10, 4, .2), (9, 2, 1, np.nan)])
    assert measure == {(10., 4.): (.2, (112, 307))}
    assert conflicts == 0
