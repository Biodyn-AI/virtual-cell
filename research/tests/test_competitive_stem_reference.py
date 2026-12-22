import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_named_axes_are_reordered_without_collapsing_duplicates():
    from competitive_stem_reference import named_indices

    assert named_indices(["T2", "T1", "T3"], ["T3", "T2"]).tolist() == [2, 0]
    with pytest.raises(ValueError, match="uplicate"):
        named_indices(["G1", "G1"], ["G1"])
    with pytest.raises(ValueError, match="issing"):
        named_indices(["T1"], ["T2"])


def test_own_target_exclusion_and_strict_all_target_sensitivity():
    from competitive_stem_reference import score_rows

    genes = np.array(["A", "B", "x", "y", "z"])
    truth = np.array([[100., 3., 2., np.nan, 1.], [1., 100., 2., 3., np.nan]])
    profiles = {"model": np.array([[-999., 3., 2., 50., 1.], [1., -999., 2., 3., 80.]]),
                "abstain": np.zeros_like(truth)}
    own = score_rows(["A", "B"], genes, np.ones(5, bool), truth, profiles, min_genes=2)
    strict = score_rows(["A", "B"], genes, ~np.isin(genes, ["A", "B"]), truth, profiles, min_genes=2)
    for normal, conservative in zip(own, strict):
        assert normal["n"] == 3 and conservative["n"] == 2
        assert normal["methods"]["model"]["mae"] == 0
        assert normal["methods"]["model"]["correlation"] == pytest.approx(1.)
        assert normal["methods"]["abstain"]["constant"]
        assert conservative["methods"]["abstain"]["correlation"] == 0


def test_target_paired_uncertainty_uses_the_within_target_difference():
    from competitive_stem_reference import summarize

    rows = [{"target": gene, "n": 101,
             "methods": {"kernel": {"mae": value, "correlation": value + .04, "constant": False},
                         "liu": {"mae": value + .03, "correlation": value, "constant": False}}}
            for gene, value in zip("ABCD", [.1, .3, .8, .2])]
    stats = summarize(rows, [("kernel", "liu")])
    paired = stats["paired"]["kernel_minus_liu"]
    np.testing.assert_allclose(paired["correlation"]["ci95"], [.04, .04])
    np.testing.assert_allclose(paired["mae"]["ci95"], [-.03, -.03])
    assert paired["correlation"]["wins"] == paired["mae"]["wins"] == 4


def test_intervention_specificity_removes_common_pattern_and_ties_identical_profiles():
    from competitive_stem_reference import specificity

    truth = np.array([[1., 5., -1., 3.], [1., 5., -3., 5.], [2., 6., -2., 4.]])
    common = np.broadcast_to(truth.mean(axis=0), truth.shape)
    scores = specificity(truth, {"correct": truth, "common": common}, np.ones(4, bool))
    assert scores["correct"]["centered_correlation"] == pytest.approx(1.)
    assert scores["correct"]["centered_identification"]["median_rank"] == 1.
    assert scores["common"]["centered_correlation"] == 0.
    assert scores["common"]["centered_identification"]["median_rank"] == 2.
