from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from review_rna_replication import study_average, counts


def test_treatment_comparisons_with_shared_cultures_get_one_study_vote():
    means = study_average([{"A": .3, "B": .4}, {"A": -.1}, {"A": -.2}])
    assert means["A"] == pytest.approx(0)
    assert means["B"] == .4
    gains = {"A": {"one": means["A"], "two": .3}, "B": {"one": means["B"], "two": .05, "three": -.051}}
    score = counts(gains, .05)
    assert score["replicated"] == []
    assert score["higher_error"] == {"A": [], "B": ["three"]}


def test_material_replication_and_leave_one_study_out_use_eligible_genes():
    gains = {"A": {"one": .11, "two": .08, "three": -.06}, "B": {"one": .09,"three": .07}, "C": {}}
    score = counts(gains, .05)
    assert score["replicated"] == ["A","B"]
    assert score["replicated_without_material_loss"] == ["B"]
    assert score["no_replicated_gain"] == ["C"]
    assert score["leave_one_study_out_replicated_counts"] == {"one":0, "two":1, "three":1}


def test_new_study_score_averages_cultures_before_applying_the_frozen_weight():
    from score_rna_study_reliability import score_panel
    obs = {"A":{"paired_log2":[-1.,-3.], "prediction":{"sustained":-4.}},
           "B":{"paired_log2":[2.,2.], "prediction":{"sustained":2.}}}
    scored = score_panel(obs, {"A":.5,"B":0.}, ["A","B"])
    assert scored["mae"] == {"constant":2., "uniform_half":.5, "donor_full":1., "frozen_weights":1.}
