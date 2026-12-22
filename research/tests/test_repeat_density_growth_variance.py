import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_density_growth_variance import rates


def test_shared_exponential_and_plate_isolation():
    g = pd.DataFrame(
        {
            "site": ["x"] * 4,
            "plate": ["p", "p", "q", "q"],
            "line": ["x"] * 4,
            "state": ["s"] * 4,
        }
    )
    a = np.array([4.0, 9.0, 4.0, 9.0])
    for j, t in enumerate([0, 12, 24, 36, 48]):
        g[f"count{t}"] = (a + 1) * np.exp2(np.array([0.3, 0.3, 0, 0]) * j) - 1
    methods = rates(g)
    assert len(methods) >= 24
    assert all(np.allclose(p, [0.6, 0.6, 0.0, 0.0]) for p in methods.values())
