from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from superiority_drug_copula import normal_scores, to_physical


def test_missing_values_and_ties_retain_order():
    x = np.array([[0, 0.5], [1, 0.5], [1, 0.5], [3, np.nan], [4, 0.5]])
    z, q = normal_scores(x, np.array([[1, 0.5], [8, np.nan]]))
    assert z[1, 0] == z[2, 0] and q[0, 0] == z[1, 0] and q[1, 0] > q[0, 0]
    assert np.isnan(q[1, 1])
    np.testing.assert_allclose(to_physical(x, z)[:, 0], x[:, 0], atol=1e-10)
    np.testing.assert_allclose(to_physical(x, z)[:3, 1], 0.5)
