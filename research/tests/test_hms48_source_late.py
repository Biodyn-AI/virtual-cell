from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hms48_source_late import unpaired_fold, balanced_origin_slope


def test_late_counts_align_fields_with_different_well_ids():
    a = Counter({("A",1):10,("A",2):3,("B",1):40})
    b = Counter({("C",1):20,("D",1):80,("D",2):2})
    assert unpaired_fold(a,b) == pytest.approx(2.0)


def test_regression_slope_balanced_per_compound():
    rows = [{"compound":"A","fixed_log2_change":1,"observed_log2_change":1}] * 4
    rows += [{"compound":"B","fixed_log2_change":1,"observed_log2_change":3}]
    assert balanced_origin_slope(rows) == pytest.approx(2)
