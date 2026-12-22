from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hms48_source import dna_bands, matched_counts


def test_equal_well_log_folds_use_only_common_positions():
    early = Counter({("A", 1): 2, ("A", 2): 4, ("B", 1): 100, ("C", 1): 10})
    late = Counter({("A", 1): 8, ("B", 1): 100, ("C", 2): 40})
    wells, fold = matched_counts(early, late, set(early) & set(late))
    assert wells == {"A": [2, 8], "B": [100, 100]}
    assert fold == pytest.approx(2.0)


def test_dna_bands_preserve_outliers_and_missing():
    bands = dna_bands([1, 2, 2 ** 1.5, 4, 8, 0], 2)
    assert bands["counts"] == [1, 1, 1, 1, 1]
    assert bands["missing"] == 1
    assert sum(bands["fractions"]) == pytest.approx(1)
