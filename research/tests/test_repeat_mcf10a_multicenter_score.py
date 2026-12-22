import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_mcf10a_multicenter_score import count_from_gr, multinomial, compare_losses


def test_count_inverse_preserves_time_zero_and_untreated():
    assert np.allclose(
        count_from_gr(
            np.array([[-1.0, 0.0, 1.0]]), np.repeat(80.0, 3), np.repeat(20.0, 3)
        ),
        [[0.0, 20.0, 80.0]],
    )
    with pytest.raises(ValueError, match="untreated"):
        count_from_gr(np.ones((1, 1)), np.array([10]), np.array([10]))


def test_exact_whole_drug_distribution_and_rival_reselection():
    weights, p = multinomial(2)
    assert np.allclose(p, [0.25, 0.5, 0.25]) and np.allclose(p @ weights, [0.5, 0.5])
    # Each incumbent excels in a different drug. Only the balanced bootstrap favors the candidate.
    by = np.array([[[0.4, 0.0, 1.0], [0.4, 1.0, 0.0]]])
    out = compare_losses(["candidate", "a", "b"], "candidate", by)
    assert out["gain"] == pytest.approx(0.1)
    assert out["gain_interval_95"] == pytest.approx([-0.4, 0.1])
