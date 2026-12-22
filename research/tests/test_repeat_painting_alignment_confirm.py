from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_alignment_confirm import squared_stack, secondary


def test_squared_stack_is_convex_and_chooses_valid_prediction():
    rng = np.random.default_rng(413)
    truth = rng.normal(size=(45, 8))
    oof = {"good": truth + 0.02, "bad": truth + 5.0}
    w = squared_stack(oof, truth)
    assert w["good"] > 0.99
    np.testing.assert_allclose(sum(w.values()), 1)


def test_featurewise_stacking_chooses_opposite_experts_for_two_outputs():
    rng = np.random.default_rng(821)
    y = rng.normal(size=(90, 2))
    oof = {"first": y + np.array([0.01, 3]), "second": y + np.array([3, 0.01])}
    out, _ = secondary(oof, y, oof, {"first": 0.5, "second": 0.5})
    assert np.abs(out["feature_specific_stack"] - y).mean() < 0.05
