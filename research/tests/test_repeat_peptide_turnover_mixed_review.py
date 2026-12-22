import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_peptide_turnover_mixed_review import combined


def test_smaller_budget_stays_in_field_with_its_own_name_and_aligned_ids():
    ids = np.array(["A", "B"])
    a = {"ids": ids, "names": np.array(["r"]), "values": np.array([[0.4], [0.5]])}
    names, values = combined(a, a, a)
    assert names == ["r", "historical_time/r", "original_budget/r"]
    assert values.shape == (2, 3) and np.all(values[0] == 0.4)
    with pytest.raises(ValueError):
        combined(a, a, a | {"ids": ids[::-1]})
