import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_perturbation_clock_support import fixed_backbone_curves


def test_strict_clock_curve_uses_only_two_distinct_backbones_observed_in_every_culture():
    rows = [
        ["A", 0, s, r, t, q]
        for s in ("E", "F")
        for r in (1, 2, 3)
        for t, q in ((3, 0.8), (6, 0.65), (24, 0.4))
    ]
    rows += [
        ["A", 0, "J", 1, 3, 0.99],
        ["A", 0, "J", 1, 6, 0.99],
        ["A", 0, "J", 1, 24, 0.99],
    ]
    rows += [["B", 0, "K", r, t, 0.6] for r in (1, 2, 3) for t in (3, 6, 24)]
    frame = pd.DataFrame(
        rows, columns=["gene", "arm", "backbone", "rep", "hour", "old"]
    )
    out = fixed_backbone_curves(frame, full=True)
    assert list(out.index) == [("A", 0)]
    np.testing.assert_allclose(out.iloc[0].to_numpy(), [0.8, 0.65, 0.4])


def test_single_time_only_unmatched_peptides_do_not_define_a_three_clock_curve():
    rows = [
        ["G", 0, s, 1, t, v]
        for t, v in ((3, 0.8), (6, 0.7), (24, 0.3))
        for s in [str(t) + "_one", str(t) + "_two"]
    ]
    frame = pd.DataFrame(
        rows, columns=["gene", "arm", "backbone", "rep", "hour", "old"]
    )
    assert fixed_backbone_curves(frame, full=False).empty
