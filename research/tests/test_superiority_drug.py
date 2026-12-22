import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from superiority_drug import encode, ridge_panel, stratified_weights


def test_unknown_lineage_has_no_borrowed_tissue_effect():
    x = np.arange(20, dtype=float).reshape(10, 2)
    a, b = encode(
        x, np.array(["a"] * 5 + ["b"] * 5), x[:1], np.array(["other"]), True, False
    )
    assert a.shape == (10, 4) and b.shape == (1, 4)
    np.testing.assert_array_equal(b[0, 2:], [0, 0])


def test_robust_fit_returns_bounded_predictions_with_missing_labels():
    r = np.random.default_rng(42)
    x = r.normal(size=(38, 3))
    y = np.column_stack([0.5 + 0.2 * np.tanh(x[:, 0]), np.full(38, 0.75)])
    y[::3, 0] = np.nan
    pred = ridge_panel(x, y, x, np.repeat(3.0, 3), "logit", True)
    assert np.isfinite(pred).all() and (pred >= 0).all() and (pred <= 1).all()
    np.testing.assert_allclose(pred[:, 1], 0.75, atol=1e-10)


def test_weight_selection_does_not_use_test_patients():
    y = np.tile(np.linspace(0.05, 0.95, 30)[:, None], (1, 8))
    train = {"good": y.copy(), "bad": 1.0 - y}
    weights = stratified_weights(train, y)
    assert weights.shape == (2, 8)
    np.testing.assert_allclose(weights.sum(axis=0), 1)
    assert (weights[0] > 0.98).all()
