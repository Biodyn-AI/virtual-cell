import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_metabolic_essentiality_multitask import binary_metrics, guide_dropout


def test_average_precision_counts_ties_as_one_threshold():
    m = binary_metrics(
        [True, False, True, False], [1.0, 1.0, 0.0, 0.0], [True, True, False, False]
    )
    assert m["average_precision"] == 0.5
    assert m["balanced_accuracy"] == 0.5
    assert m["MCC"] == 0.0
    assert m["n"] == 4


def test_twofold_relative_drop_after_depth_correction():
    assert guide_dropout(100, 100, 1000, 2000) == pytest.approx(-1, abs=0.01)


def test_deletion_respects_isozymes_and_activity_witness():
    cobra = pytest.importorskip("cobra")
    from simulate_metabolic_essentiality_multitask import simulate_deletions

    m = cobra.Model("toy")
    substrate, product = (cobra.Metabolite(n, compartment="c") for n in ("s", "p"))
    source = cobra.Reaction("source")
    source.bounds = (0.0, 3.0)
    source.add_metabolites({substrate: 1.0})
    pathway = cobra.Reaction("main")
    pathway.add_metabolites({substrate: -1, product: 1})
    pathway.gene_reaction_rule = "A and (B or C)"
    growth = cobra.Reaction("growth")
    growth.add_metabolites({product: -1.0})
    m.add_reactions([source, pathway, growth])
    m.objective = growth
    out = simulate_deletions(m)
    assert out["genes"]["A"]["loss"] == 1
    assert out["genes"]["B"]["growth"] == pytest.approx(3.0)
    assert out["genes"]["B"]["blocked_reactions"] == 0


def test_donor_fit_is_usable_with_constant_mechanistic_feature():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    from score_metabolic_essentiality_multitask import donor_fit

    x = np.array([[-2.0, 0.5], [-1.0, 0.5], [1.0, 0.5], [2.0, 0.5]])
    p, meta = donor_fit(x, [False, False, True, True], x)
    assert p[0] < p[1] < 0.5 < p[2] < p[3]
    assert abs(meta["coefficients"][2]) < 1e-8


def test_replication_drops_duplicate_gene_ids_and_requires_negative_effect_for_fdr_call():
    from score_metabolic_essentiality_replication import unique_observations

    observed, repeated = unique_observations(
        [
            ("A", -0.3, 0.01),
            ("B", 0.8, 0.001),
            ("C", -1.0, 0.9),
            ("D", -0.5, 0.01),
            ("D", 1.0, 0.7),
        ]
    )
    assert set(observed) == {"A", "B", "C"} and repeated == ["D"]
    assert {g for g, row in observed.items() if row["depleted"]} == {"A"}


def test_paired_stratified_bootstrap_equal_rankings_have_zero_gain():
    from score_metabolic_essentiality_replication import paired_ap_interval

    labels = [True, False, True, False]
    scores = [2.0, 1.0, 1.0, 0.0]
    interval = paired_ap_interval(labels, scores, scores, replicates=10)
    assert interval["interval_95"] == [0.0, 0.0]


def test_paired_bootstrap_detects_perfect_vs_inverted_ranking():
    from score_metabolic_essentiality_replication import paired_ap_interval

    labels = [True, False, True, False]
    improved = [1.0, 0.0, 1.0, 0.0]
    control = [0.0, 1.0, 0.0, 1.0]
    interval = paired_ap_interval(labels, improved, control, replicates=10)
    assert interval["interval_95"] == [0.5, 0.5]
