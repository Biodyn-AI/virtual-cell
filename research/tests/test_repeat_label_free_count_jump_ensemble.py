import numpy as np
from repeat_label_free_count_jump_ensemble import fit_weights, unit_weights


def test_repeated_fields_do_not_give_one_physical_date_extra_weight():
    assert np.allclose(unit_weights(["a", "b", "b", "b"]), [0.5, 1 / 6, 1 / 6, 1 / 6])


def test_nonnegative_error_fit_learns_known_orthogonal_mixture():
    x = np.array([[0, 1.0], [1, 0], [0.5, 1.5], [1.8, 0.8]])
    y = x @ np.array([0.25, 0.75])
    w = fit_weights(x, y, np.full(4, 0.25), 0)
    assert np.allclose(w, [0.25, 0.75], atol=1e-8)
