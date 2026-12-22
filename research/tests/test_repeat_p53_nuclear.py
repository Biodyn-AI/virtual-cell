import numpy as np

from repeat_p53_nuclear import history, score_groups


def test_history_only_exposes_native_preissue_samples():
    native = np.arange(2 * 180., dtype=float).reshape(2, 180)
    native[0,91:] = np.nan
    native[1,10] = np.nan
    values, take = history(native, 8)
    np.testing.assert_array_equal(take, [True, False])
    np.testing.assert_array_equal(values[0], np.arange(0., 91, 5))


def test_same_cell_nuclei_share_weight_before_field_aggregation():
    errors = np.array([[0., 8.], [0., 8.], [8., 0.], [1., 1.]])
    fields = np.array(["A", "A", "A", "B"])
    cells = np.array(["pair", "pair", "single", "other"])
    groups, values = score_groups(errors, fields, cells)
    assert groups.tolist() == ["A", "B"]
    np.testing.assert_allclose(values, [[4., 4.], [1., 1.]])
