import numpy as np
from repeat_drug_dynamics_data import interpolate_prefix, phase_label, selected_rows


def test_future_fields_are_never_converted():
    rows = [["0", "1"], ["12", "3"], ["24", "8"], ["48", "private"]]
    selected = list(selected_rows(rows, 0, 24))
    assert [float(row[1]) for _, row in selected] == [1, 3, 8]
    assert list(selected_rows(rows, 0, 12))[-1][0] == 12


def test_units_and_brackets():
    assert phase_label("Paclitaxel 2 nM") == ("paclitaxel", 0.002)
    assert phase_label("DOX 6.25") is None
    t = np.array([0, 8, 16, 24, 32])
    x = interpolate_prefix(t, np.array([2, 4, 8, 16, 9323]), 24, 1)
    assert np.isclose(x[-1], np.log2(17))
