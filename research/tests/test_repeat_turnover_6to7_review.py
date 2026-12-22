import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_6to7_review import acquisition_scores, read_held


def test_single_acquisition_scores_all_genes_without_inventing_a_dish_reference():
    ids = np.array(["A", "B", "C"])
    observed = np.array([[0.2], [0.8], [np.nan]])
    forecast = np.array([[0.1, 0.2], [0.9, 0.8], [0.5, 0.1]])
    point = acquisition_scores(
        ids, forecast, observed, ["candidate", "other"], "candidate", ["June"], {}, 200
    )
    assert point["issued"] == 3 and point["measured"] == 2
    assert point["scores"]["candidate"] == pytest.approx(0.1)
    assert point["held_dish_reference"] == {"proteins": 0}
    assert point["omit_physical"] == {} and point["independent_intervals"]["gene_dish"][
        "gain95"
    ] == pytest.approx([-0.1, -0.1])


def test_reviewer_does_not_accept_late_values_on_a_calibration_row(tmp_path):
    ids = np.array(["A", "B", "C"])
    active = np.array([True, False, False])
    early = np.array([[0.9, np.nan], [0.8, np.nan], [0.5, np.nan]])
    physical = np.array(["June", ""])
    np.savez(
        tmp_path / "madrid_blind.npz",
        ids=ids,
        anchor=active,
        early=early,
        physical=physical,
    )
    np.savez(tmp_path / "madrid_truth.npz", ids=ids, late=early, physical=physical)
    with pytest.raises(ValueError, match="calibrat"):
        read_held(tmp_path, "madrid", ids[~active])


def test_held_coverage_stratification_uses_all_issued_early_genes():
    from repeat_turnover_6to7_review import endpoint_coverage

    early = np.array([[0.2, np.nan], [0.4, 0.4], [0.6, np.nan], [0.8, 0.8]])
    late = np.array([[np.nan, np.nan], [0.2, 0.3], [np.nan, np.nan], [0.7, np.nan]])
    cover = endpoint_coverage(early, late)
    assert cover["all"] == {"issued": 4, "measured": 2, "paired_physical_slots": 3}
    assert [v["measured"] for v in cover["by_early_quartile"]] == [0, 1, 0, 1]
    assert cover["by_observed_early_series"]["1"]["measured"] == 0


def test_original_chain_rejects_mismatched_deposit_names_and_checksums(tmp_path):
    import hashlib
    import json

    import pytest
    from repeat_turnover_6to7_review import native_receipt

    raw = tmp_path / "original.raw.gz"
    raw.write_bytes(b"original-native-bytes")
    one = hashlib.sha1(raw.read_bytes()).hexdigest()
    two = hashlib.sha256(raw.read_bytes()).hexdigest()
    raw.with_name(raw.name + ".sha256").write_text(two)
    folder = tmp_path / "instrument"
    folder.mkdir()
    original = {raw.name: {"sha256": two, "deposit_sha1": one}}
    (folder / "deposited_originals.json").write_text(json.dumps(original))
    assert native_receipt(folder, [raw], {raw.name: one}) == original
    with pytest.raises(ValueError, match="File roster"):
        native_receipt(folder, [], {raw.name: one})
    with pytest.raises(ValueError, match="PRIDE"):
        native_receipt(folder, [raw], {raw.name: "wrong"})
    raw.with_name(raw.name + ".sha256").write_text("bad")
    with pytest.raises(ValueError, match="transfer"):
        native_receipt(folder, [raw], {raw.name: one})


def test_residual_profile_uses_early_quartiles_and_physical_denominators():
    from repeat_turnover_6to7_review import residual_profile

    early = np.array([[0.2, np.nan], [0.4, 0.4], [0.6, np.nan], [0.8, 0.8]])
    obs = np.array([[0.1, np.nan], [np.nan, np.nan], [0.15, 0.25], [0.5, 0.7]])
    pred = np.array([[0.3, 0.1], [0.5, 0.55], [0.35, 0.2], [0.4, 0.6]])
    report = residual_profile(early, obs, pred, ["project", "exact"], ["project"])
    first = report["early_quartile"][0]
    assert first["issued"] == 1 and first["measured"] == 1
    assert first["models"]["project"]["bias"] == pytest.approx(0.2)
    assert first["best_bank_mae"] == pytest.approx(0.0)
    assert report["early_quartile"][1] == {"issued": 1, "measured": 0}
    repeated = report["early_series"]["2"]
    assert repeated["issued"] == 2 and repeated["measured"] == 1
    assert repeated["observed_mean"] == pytest.approx(0.6)
    assert repeated["models"]["project"]["bias"] == pytest.approx(-0.2)


def test_score_agreement_checks_method_identity_all_rivals_and_physical_denominators():
    from repeat_turnover_6to7_review import score_agreement

    main = {
        "issued": 3,
        "scored": 2,
        "rank": 2,
        "gain": -0.1,
        "scores": {"other": {"mae": 0.1}, "self": {"mae": 0.2}},
    }
    indie = {
        "issued": 3,
        "measured": 2,
        "rank": 2,
        "gain_vs_best": -0.1,
        "scores": {"self": 0.2, "other": 0.1},
    }
    remote = {
        "issued": 3,
        "measured": 2,
        "methods": ["self", "other", "extra"],
        "mae": [0.2, 0.1, 0.4],
    }
    assert score_agreement(main, indie, remote) == {
        "scores": 2,
        "max_abs_score_difference": 0.0,
        "gain_difference": 0.0,
    }
    with pytest.raises(ValueError):
        score_agreement(main, indie, remote | {"mae": [0.19, 0.1, 0.4]})
    with pytest.raises(ValueError):
        score_agreement(main, indie | {"scores": {"self": 0.2}}, remote)
    with pytest.raises(ValueError):
        score_agreement(main, indie, remote | {"measured": 1})


def test_gene_name_join_checks_case_ambiguity_and_arbitrary_source_order():
    from repeat_turnover_6to7_review import name_order

    np.testing.assert_array_equal(
        name_order(["AB", "C19orf1"], ["C19ORF1", "AB"]), [1, 0]
    )
    with pytest.raises(ValueError):
        name_order(["C19orf1", "C19ORF1"], ["C19ORF1", "OTHER"])
    with pytest.raises(ValueError):
        name_order(["A", "B"], ["A", "A"])
    with pytest.raises(ValueError):
        name_order(["A", "B"], ["A", "C"])
