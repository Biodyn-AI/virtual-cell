from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_confirmation_score import align


def test_alignment_reorders_rows_without_reweighting_duplicate_ids():
    bank = {"ids1": np.array(["b", "a"]), "values1": np.array([12, 23])}
    np.testing.assert_array_equal(align(bank, np.array(["a", "b"]), 1), [23, 12])
    with pytest.raises(ValueError):
        align(bank, np.array(["a", "a", "b"]), 1)
    with pytest.raises(ValueError):
        align(
            {"ids1": np.array(["a", "a", "b"]), "values1": np.array([4, 3, 7])},
            np.array(["a", "b"]),
            1,
        )


def test_shared_compound_sensitivity_requires_observed_full_targets_in_both_assays():
    from repeat_painting_confirmation_score import shared_targets

    original = {"ids31": np.array(["c", "a", "b"]), "ids32": np.array(["a", "b", "d"])}
    measured = {"ids": np.array(["a", "b", "c", "d"])}
    for site in (31, 32):
        measured[f"profile{site}"] = np.ones((2, 4, 16))
    measured["profile32"][:, 1, 0] = np.nan
    assert shared_targets(original, measured, [31, 32]) == {"a"}
