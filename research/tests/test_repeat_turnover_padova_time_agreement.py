import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_repeated_donors_in_bootstrap_contribute_only_real_distinct_pairs():
    from repeat_turnover_padova_time_agreement import resample_pairs

    membership = np.array(["A", "A", "B", "B"])
    pairs = {
        (0, 1): 0.2,
        (2, 3): 0.2,
        (0, 2): 0.7,
        (0, 3): 0.7,
        (1, 2): 0.7,
        (1, 3): 0.7,
    }
    out = resample_pairs(membership, pairs)
    assert np.allclose(out["within"]["ci95"], [0.2, 0.2])
    assert np.allclose(out["across"]["ci95"], [0.7, 0.7])
