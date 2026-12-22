import numpy as np
import pytest
from repeat_hspc_sister_seal import check_bank


def test_sister_submission_preserves_exact_cells_and_valid_survival():
    ids = ["Paris/1","Yale/8"]
    s = np.tile([.9,.8,.55,.3], (2,2,1))
    check_bank(ids, ["a","b"], s, ids)
    with pytest.raises(ValueError):
        check_bank(ids, ["a","b"], s, list(reversed(ids)))
    with pytest.raises(ValueError):
        check_bank(ids, ["a","b"], s[:, :, ::-1], ids)
