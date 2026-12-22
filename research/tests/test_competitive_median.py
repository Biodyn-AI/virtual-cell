import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from competitive_median import local_forecast, retention_forecast


def test_similar_intervention_median_and_unsupported_input():
    signatures = np.array([[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [-1.0, 0.0]])
    means = np.array([[1.0, 8.0], [3.0, 6.0], [15.0, 2.0], [17.0, 0.0]])
    actual = local_forecast(signatures, means, np.array([[1.0, 0.0], [0.0, 0.0]]), 2, 0.5)
    assert np.allclose(actual[0], [5.5, 5.5])
    assert np.allclose(actual[1], [9.0, 4.0])


def test_direct_ratio_uses_training_targets_and_preserves_other_readouts():
    means = np.array([[2.0, 30.0, 10.0], [10.0, 4.0, 10.0]])
    control = np.array([10.0, 20.0, 5.0])
    with_direct = retention_forecast(means, [0, 1], control, np.array([[4.0, 12.0, 3.0]]), [2])
    assert np.allclose(with_direct, [[4.0, 12.0, 1.0]])


def test_portable_unconditional_model_scores_any_measured_target():
    from competitive_median import predict_median

    model = dict(
        genes=np.array(['A', 'B', 'C']),
        median=np.array([2.0, 3.0, 5.0]),
        control=np.array([4.0, 2.0, 1.0]),
        retention=0.2,
    )
    assert np.allclose(predict_median(model, 'B'), [2.0, 0.4, 5.0])
    import pytest

    with pytest.raises(ValueError):
        predict_median(model, 'UNKNOWN')
