import numpy as np
from scripts.audit1119 import controls, explicit_mse, retrieval, aggregate, replicate


def test_controls_exclude_nominee_and_cover_all_interior_tenths():
    rows = controls(["left", "adapt_0.05", "right"])
    assert len(rows) == 11
    matrices = np.array([[[0.0, 0.0]], [[8.0, 8.0]], [[10.0, 10.0]]])
    mse = explicit_mse(matrices, np.array([[2.0, np.nan]]), rows)
    assert rows[mse.argmin()][0] == "left 80% + right 20%"
    assert mse.min() < 1e-20


def test_expected_credit_for_ties():
    y = np.array([[1.0, 2.0, np.nan], [3.0, 1.0, np.nan]])
    assert retrieval(y, np.zeros((2, 3))) == 0.5
    assert retrieval(y, np.nan_to_num(y)) == 1.0
    assert retrieval(y, -np.nan_to_num(y)) == 0.0


def test_strata_not_pooled_by_cell_count():
    values = {"a": 0.0, "b": 1.0, "c": 1.0}
    assert aggregate(values, {"a": "one", "b": "two", "c": "two"}) == 0.5


def test_visible_only_reconstruction_on_identity_prior():
    x = np.array([[1.0, 2.0, np.nan], [3.0, 5.0, np.nan]])
    p = replicate(x, [np.eye(6), np.eye(6)])
    assert p.shape == (2, 3)
    np.testing.assert_allclose(p[1], replicate(x[1:], [np.eye(6), np.eye(6)])[0])


def test_duplicate_entry_requires_every_measured_output_to_match():
    from scripts.audit1119 import distinct

    truth = np.zeros((1, 10))
    estimates = np.ones((2, 1, 10))
    rows = controls(["a", "b"])
    assert distinct({"s": (truth, estimates)}, rows) == 1
    estimates[1, 0, -1] = 2
    assert distinct({"s": (truth, estimates)}, rows) == 11
    truth[0, -1] = np.nan
    assert distinct({"s": (truth, estimates)}, rows) == 1
