from pathlib import Path
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_painting_crossstudy_select import selected


def test_equal_site_ratio_selection_and_exact_tie_break():
    methods = ["alignment/alignment_stack", "z", "a"]
    m = np.array([[100, 90, 90], [1, 0.8, 0.8], [50, 44, 44.0]])
    ranks, ratios = selected(m, methods, 0)
    assert [methods[k] for k in ranks] == ["a", "z", "alignment/alignment_stack"]
    np.testing.assert_allclose(ratios[1], (0.9 + 0.8 + 0.88) / 3)
