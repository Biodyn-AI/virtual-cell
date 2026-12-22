import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_rich_field_review import align_bank


def test_reorders_accessions_and_collapses_only_within_their_recorded_gene():
    ids = np.array(["c", "a", "b"])
    values = np.array([[0.7], [0.1], [0.5]])
    genes = np.array(["ONE", "TWO"])
    arrays = align_bank(ids, values, genes, {"a": "ONE", "b": "ONE", "c": "TWO"})
    np.testing.assert_array_equal(arrays, [[0.3], [0.7]])
    with pytest.raises(ValueError, match="different"):
        align_bank(ids, values, np.array(["ONE"]), {"a": "ONE", "b": "ONE", "c": "TWO"})


def test_refuses_duplicate_or_missing_raw_identity_and_nonfinite_forecast():
    values = np.array([[0.5], [0.6]])
    for ids in (["a", "a"], ["a", "c"]):
        with pytest.raises(ValueError):
            align_bank(ids, values, ["a", "b"])
    with pytest.raises(ValueError):
        align_bank(["a", "b"], [[np.nan], [0.6]], ["a", "b"])
