from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pancrispr_avana_score import prediction_rows, bootstrap_weights


def test_streamed_methods_follow_the_stored_axis(tmp_path):
    file = tmp_path / "forecasts.npz"
    forecasts = np.arange(60, dtype="f4").reshape(3, 4, 5)
    np.savez_compressed(file, methods=["A", "B", "C"], forecasts=forecasts)
    for i, (name, prediction) in enumerate(prediction_rows(file)):
        assert name == "ABC"[i]
        np.testing.assert_equal(prediction, forecasts[i])
    np.savez(file, methods=["A", "A", "C"], forecasts=forecasts)
    with pytest.raises(ValueError, match="method"):
        list(prediction_rows(file))


def test_bootstrap_counts_reproduce_patient_resampling():
    losses = np.array([4.5, 1, 0, 3])
    indices = np.random.default_rng(81572).integers(0, 4, (19, 4))
    weights = bootstrap_weights(4, 19)
    np.testing.assert_allclose(weights @ losses, losses[indices].mean(1))
