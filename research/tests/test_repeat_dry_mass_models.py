import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dry_mass_models import acquisition_folds, ridge_transfer


def test_cells_recorded_together_always_share_a_cv_fold():
    frame = pd.DataFrame({"study": ["X"] * 8, "acquisition": list("aabbccdd")})
    folds = acquisition_folds(frame)
    assert len(set(folds)) >= 2
    for _, idx in frame.groupby("acquisition").indices.items():
        assert len(set(folds[idx])) == 1


def test_residual_model_preserves_per_cell_mass_rate_when_it_explains_every_training_example():
    x = np.arange(20).reshape(10, 2)
    y = np.linspace(0.05, 0.1, 10)
    p = ridge_transfer(x, y, x[:2], y, np.array([-0.02, 0.13]), np.ones(10) / 10)
    np.testing.assert_allclose(p, [-0.02, 0.13])
