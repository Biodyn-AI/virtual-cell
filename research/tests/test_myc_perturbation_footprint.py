from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_difference_of_differences_rejects_drug_time_and_replicate_specific_effects():
    from review_myc_perturbation_footprint import donor_ranks
    frame = {}
    for line in ("MCF10A", "MYCER"):
        for hour in (0, 8, 24):
            for rep in (1, 2, 3):
                common = 2 if hour else 1
                active = line == "MYCER" and hour > 0
                frame[f"{line}_{hour}h_{rep}"] = [100*common*(4 if active else 1),
                    100*common*(0.25 if active else 1), 100*common,
                    100*common*(5 if active and rep != 2 else 1)]
    ranks = donor_ranks(pd.DataFrame(frame, index=["up","down","common","one"]))
    assert list(ranks["up"].index) == ["up"]
    assert list(ranks["down"].index) == ["down"]
    assert ranks["up"]["up"] == pytest.approx(2)
    assert ranks["down"]["down"] == pytest.approx(2)


def test_rank_panel_offset_invariance_and_gene_direction():
    from review_myc_perturbation_footprint import score
    values = pd.Series({"u1":1., "u2":3., "d":-2.})
    panels = {"up":["u1","u2"], "down":["d"]}
    assert score(values, panels)["score"] == 2.
    assert score(values + 8., panels)["score"] == 2.


def test_matching_excludes_all_targets_and_reuses_no_control():
    from review_myc_perturbation_footprint import expression_controls
    baseline = pd.Series({"u":1., "d":3., "c1":.99, "c2":1.1, "c3":2.99, "unused":1.001})
    matched = expression_controls({"up":["u"],"down":["d"]}, baseline, {"u","d","unused"})
    assert matched == {"u":"c1", "d":"c3"}


def test_pair_label_flips_retain_pairing_and_average_on_linear_scale():
    from review_myc_perturbation_footprint import contrast
    frame = pd.DataFrame({"c1":[2.], "e1":[8.], "c2":[6.], "e2":[3.]})
    groups = [("c1","e1"),("c2","e2")]
    assert contrast(frame, groups).iloc[0] == pytest.approx(np.log2(11/8))
    assert contrast(frame, groups, [1,0]).iloc[0] == pytest.approx(np.log2(5/14))
