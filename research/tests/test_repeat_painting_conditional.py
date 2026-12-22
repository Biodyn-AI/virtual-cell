from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_conditional import gates, conditional_weights, predict_regimes


def test_response_groups_allocate_each_compound_once():
    train = np.linspace(0, 20, 200)
    expected = gates(train, np.array([-100.0, 10.0, 150.0]), (0.25, 0.75, 0.98))
    np.testing.assert_allclose(expected.sum(1), 1)
    assert np.all(expected >= 0)
    assert expected[0, 0] == expected[-1, -1] == 1


def test_experts_specialize_from_calibration_only():
    n = 180
    values = np.linspace(-4, 4, n)
    membership = np.stack([values < 0, values >= 0], 1).astype(float)
    experts = np.stack([values, -values], 1)
    truth = np.where(values < 0, values, -values)
    weights = conditional_weights(experts, truth, membership)
    predicted = predict_regimes(experts, membership, weights)
    np.testing.assert_allclose(weights.sum(1), 1.0, atol=1e-8)
    assert np.mean(abs(predicted - truth)) < 0.1
