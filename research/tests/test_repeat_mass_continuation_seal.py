import numpy as np
import pytest
from repeat_mass_continuation_seal import check


def test_frozen_continuation_bank_requires_same_order_rows_and_both_labels():
    p = np.full((2, 3, 2), 0.5)
    ids = ["cell1", "cell2", "cell3"]
    names = ["prior", "physical"]
    check(ids, names, ["original", "position"], p, ids)
    with pytest.raises(ValueError):
        check(ids, names, ["position", "original"], p, ids)
    with pytest.raises(ValueError):
        check(ids, names, ["original", "position"], p, ids[::-1])
    p[0, 1, 1] = -1
    with pytest.raises(ValueError):
        check(ids, names, ["original", "position"], p, ids)
