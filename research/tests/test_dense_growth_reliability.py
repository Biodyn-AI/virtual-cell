import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dense_growth_reliability import posterior_curvature


def test_constant_exponential_is_exact_and_isolated():
    x = np.arange(5, dtype=float) * 0.28
    logs = np.stack([x, x + 5.0, np.array([3, 5, 7, 9, 11])])
    g = pd.DataFrame(
        dict(
            site=["s"] * 3,
            plate=["a", "a", "b"],
            line=["l"] * 3,
            drug=["D", "C", "D"],
            dose=[1.0, 0.0, 1.0],
            state=[""] * 3,
        )
    )
    for k, v in posterior_curvature(g, logs).items():
        assert np.allclose(v, [0.56, 0.56, 4.0]), k
