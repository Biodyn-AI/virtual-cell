import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from f147t_tp53_transfer import source_contrast, rho, within_deciles


def test_loss_of_intact_only_essentiality_predicts_positive_knockout_minus_intact_fitness():
    assert np.array_equal(source_contrast([5.0, -4.0], [-3.0, -2.0]), [8.0, -2.0])
    assert rho([1, 2, 3], [0, 0, 0]) == 0


def test_within_decile_rank_removes_a_shared_between_decile_gradient():
    baseline = np.arange(100)
    measured = np.repeat(np.arange(10) * 100, 10) + np.tile(np.arange(10), 10)
    predicted = np.repeat(np.arange(10) * 100, 10) - np.tile(np.arange(10), 10)
    assert rho(measured, predicted) > 0.9
    assert np.isclose(within_deciles(measured, predicted, baseline), -1)
