import numpy as np
import pytest
from repeat_morphology_mass_independent import aggregate, verify_rows


def test_nested_averaging_preserves_equal_drug_dose_well_and_date_weight():
    # Oversampling cells in the first well cannot increase that well's weight.
    keys = [
        ("lab", date, drug, dose, well)
        for date, drug, dose, well in [
            ("1", "a", "1", "x"),
            ("1", "a", "1", "x"),
            ("1", "a", "1", "y"),
            ("1", "a", "2", "z"),
            ("1", "b", "1", "v"),
            ("2", "a", "1", "u"),
        ]
    ]
    frame = aggregate(keys, np.array([[0, 3], [0, 3], [2, 1], [3, 5], [6, 8], [0, 4]]))
    np.testing.assert_allclose(frame[("lab", "1")], [4, 5.75])
    np.testing.assert_allclose(frame[("lab", "2")], [0, 4])


def test_independent_roster_rejects_repeated_physical_cells():
    source = [{"track_id": "a", "role": "test"}] * 2
    with pytest.raises(ValueError, match="Repeated"):
        verify_rows(source, [{"track_id": "a"}], ["a"])
