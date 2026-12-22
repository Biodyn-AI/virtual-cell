import numpy as np
import pytest

from review_respiration_lung_release import plate_errors, observed_endpoint


def test_plate_error_gives_each_cell_line_equal_weight():
    rows = [
        {"donor": name, "date": "20241217", "plate": "P"} for name in ("A", "A", "B")
    ]
    errors = np.array([[1.0, 0.0], [3.0, 2.0], [8.0, 1.0]])
    np.testing.assert_allclose(plate_errors(rows, errors), [5.0, 1.0])
    with pytest.raises(ValueError, match="single"):
        plate_errors([*rows[:-1], {**rows[-1], "plate": "Q"}], errors)


def test_endpoint_is_median_of_at_least_two_registered_cycles():
    assert observed_endpoint({"cycle0": "7", "cycle1": "3", "cycle2": "1"}) == 3.0
    assert observed_endpoint({"cycle0": "7", "cycle1": "", "cycle2": "1"}) == 4.0
    assert np.isnan(observed_endpoint({"cycle0": "", "cycle1": "", "cycle2": "1"}))
