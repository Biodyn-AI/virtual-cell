"""Small exact checks for the matched screen analysis."""

import numpy as np
import pytest

from scripts import paper_fitness as pf


def test_reorders_and_rejects_ambiguous_axes():
    assert pf.locate(["b", "c", "a"], ["a", "b"]).tolist() == [2, 0]
    for index, selected in ((["a", "a"], ["a"]), (["a"], ["b"]), (["a"], ["a", "a"])):
        with pytest.raises(ValueError):
            pf.locate(index, selected)


def test_one_missing_value_and_two_different_ties_are_excluded():
    x = np.array([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 1.0, 1.0]])
    y = np.array([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, 0.0, np.nan]])
    pred = np.array([[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0, 1.0]])
    pairs = pf.pairs_for(np.array(["a", "a"]))
    signs, mask = pf.matched_signs([x, y], pairs)
    assert mask.sum() == 2
    assert pf.score_pairs(signs[0], pred, mask, pairs).item() == 0.75
    assert pf.score_pairs(signs[1], x, mask, pairs).item() == 0.5
    assert pf.score_pairs(signs[1], np.zeros_like(y), mask, pairs).item() == 0.5


def test_block_weights_permutations_and_leave_out():
    tissues = np.array(["A", "A", "A", "B", "B", "C"])
    pairs = pf.pairs_for(tissues)
    assert pairs.shape == (4, 2)
    raw = np.array([1.0, 1.0, 1.0, 0.0])
    assert pf.average(raw, pairs, tissues) == 0.5
    assert pf.average(raw, pairs, tissues, omit=3) == 1
    assert pf.average(raw, pairs, tissues, omit=0) == 0.5
    maps = list(pf.assignments(tissues))
    assert len(maps) == 12
    assert all(idx[-1] == 5 and np.array_equal(tissues[idx], tissues) for idx in maps)
    assert pf.sign_test([1, 2, 3, 4]) == 0.125
    assert pf.sign_test([0, 0, 0, 0]) == 1


def test_identity_permutation_reference_by_hand():
    y = np.array([[1.0, 5.0], [2.0, 4.0], [3.0, 3.0], [50.0, 2.0]])
    tissue = np.array(["a", "a", "a", "b"])
    assert pf.identity_test(y, y, y, tissue)["tail_probability"] == pytest.approx(1 / 6)
    assert pf.identity_test(y, y, np.zeros_like(y), tissue)["tail_probability"] == 1
    loss = pf.replacement(y, y, tissue)
    assert loss["assigned"] == 0
    assert loss["other"] == pytest.approx(4 / 3)
    assert loss["n"] == 3


def test_rank_scale_invariance_and_symmetric_signs():
    a = np.array([[0.0, 3.0, 2.0, np.nan], [1.0, 3.0, 2.0, 1.0]])
    b = np.array([[0.0, 3.0, 2.0, 4.0], [3.0, 1.0, 2.0, 1.0]])
    values = pf.rank_rows([a, b, a * 2 + np.array([[10.0], [-1.0]])])
    assert values[0].shape == (2, 3)
    np.testing.assert_array_equal(values[0], values[2])
    assert pf.sign_test([1, -2, 3]) == pf.sign_test([-1, 2, -3])


def test_permuted_loss_includes_fixed_points():
    y = np.array([[0.0], [2.0], [9.0]])
    replacement = pf.replacement(y, y, np.array(["a", "a", "b"]))
    assert replacement["reshuffled"] == pytest.approx(1.0)
    assert replacement["other"] == pytest.approx(2.0)


def test_complete_permutation_mae_reference_distinguishes_singletons():
    y = np.array([[0.0], [2.0], [9.0]])
    tissues = np.array(["a", "a", "b"])
    exact = pf.loss_permutations(y, y, tissues)
    assert exact["mean_eligible"] == pytest.approx(1.0)
    assert exact["gain_all"] == pytest.approx(2.0 / 3)
    assert exact["tail_count"] == 1 and exact["enumerated"] == 2
    ties = pf.loss_permutations(y, np.ones_like(y), tissues)
    assert ties["tail_count"] == 2


def test_comparison_recovers_physical_agreement_and_control_ties():
    x = np.arange(6.0).reshape(3, 2)
    y = np.array([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0]])
    summary = pf.ordering([x, y], [x, np.zeros_like(y)], np.array(["a"] * 3))
    assert summary["physical"] == pytest.approx(1 / 3)
    assert summary["predicted"]["Sanger"]["Broad"] == pytest.approx(1 / 3)
    assert summary["predicted"]["Broad"]["Broad"] == pytest.approx(0.5)
    assert summary["difference"] == pytest.approx(0.5)


def test_donor_deletion_maintains_eligibility_and_rematches():
    labels = np.array(["a", "a", "a", "b", "b", "c"])
    x = np.arange(6.0).reshape(6, 1)
    y = np.array([[1.0], [1.0], [3.0], [4.0], [2.0], [5.0]])
    omission = pf.replacement_omissions(x, y, labels)
    assert len(omission) == 5
    # Deleting one of B's donors leaves a singleton. Only A remains eligible.
    np.testing.assert_allclose(
        omission[3:], pf.replacement(x[:3], y[:3], labels[:3])["gain_pct_vs_reshuffled"]
    )
    assert omission[0] == pytest.approx(pf.replacement(x[1:], y[1:], labels[1:])["gain_pct_vs_reshuffled"])


def test_paper_scores_match_historical_header():
    import json
    from pathlib import Path

    results = Path(__file__).resolve().parents[1] / "results"
    paper = json.loads((results / "paper_fitness.json").read_text())
    original = json.loads((results / "pancrispr_matched_lab_order.json").read_text())
    for assay, key in zip(pf.LABS, ["same_laboratory", "different_laboratory"]):
        for metric, value in original["profiles"][key].items():
            np.testing.assert_allclose(
                paper["native"]["previous_order_rule"][assay][metric], value, atol=1e-12, rtol=0
            )
        for panel in ("native", "primary"):
            summary = paper[panel]["joint_quartiles"]
            np.testing.assert_allclose(
                np.mean(list(summary["tissue_diagonal"][assay].values())),
                summary["predicted"][assay][assay],
            )
            assert summary["pairs"] == 11 and len(summary["difference_by_tissue"]) == 4
            assert len(summary["physical_omissions"]) == 11
            assert paper[panel]["identity"][assay]["order"]["enumerated"] == 576
