import numpy as np
import pytest
from repeat_turnover_multichemistry_data import (
    colorado_channels,
    format_panel,
    match_local,
)


def source():
    return {
        "gene": np.array(["G1", "G2", "G3"]),
        "old": np.array([[0.7, 0.6], [0.8, np.nan], [np.nan, 0.1]]),
        "old_unbounded": np.array([[0.7, 0.6], [0.8, np.nan], [np.nan, -0.02]]),
        "peptides": np.array([[2, 1], [1, 0], [0, 3]]),
        "physical": np.array(["a", "b"]),
        "hours": np.array([6, 6, 6]),
    }


def test_physical_rows_and_core_keep_original_gene_and_donor_roles():
    wide, long = format_panel(
        source(), "colorado", "normal", ["undifferentiated"] * 2, {"G1"}, {"G3"}
    )
    assert wide["gene"].tolist() == ["G1", "G3"]
    assert wide["physical"].tolist() == ["a", "b"]
    assert long["gene"].tolist() == ["G1", "G1", "G2", "G3"]
    assert long["enrolled"].tolist() == [True, True, False, True]
    assert long["novel_to_prior_assays"].tolist() == [False, False, True, False]
    assert long["old_unbounded"][-1] == -0.02
    assert np.isnan(wide["early"][1, 0])


def test_local_source_enforces_role_and_matches_physical_ids_without_relying_on_order():
    wide = {
        "gene": np.array(["A", "B"]),
        "physical": np.array(["p1", "p2"]),
        "anchor": np.array([True, False]),
    }
    late = {
        "gene": np.array(["A"]),
        "physical": np.array(["p2", "p1"]),
        "old": np.array([[0.3, 0.2]]),
    }
    arr = match_local(wide, late, "calibration")
    np.testing.assert_equal(arr, [[0.2, 0.3], [np.nan, np.nan]])
    for conflicting, error in [
        ({"gene": ["B"]}, "outside the permitted role"),
        ({"physical": ["p2", "p2"]}, "physical identities"),
        ({"gene": ["A", "A"]}, "Duplicate"),
    ]:
        broken = late | {k: np.array(v) for k, v in conflicting.items()}
        with pytest.raises(ValueError, match=error):
            match_local(wide, broken, "calibration")


def test_channel_summaries_give_each_baseline_backbone_one_vote():
    pair = {
        "gene": np.array(["A", "A", "A", "B"]),
        "sequence": np.array(["Q", "Q", "K", "L"]),
        "baseline_m0": np.array([0.6, 0.8, 0.9, 0.2]),
    }
    out = colorado_channels(np.array(["B", "A", "C"]), [pair, pair])
    np.testing.assert_allclose(
        out["baseline_m0"], [[0.2, 0.2], [0.8, 0.8], [np.nan, np.nan]]
    )


def test_permission_rejects_reassigned_anchor_before_native_target_read(tmp_path):
    import hashlib
    import json

    from repeat_turnover_6to7_data import role
    from repeat_turnover_multichemistry_data import permitted_genes

    ids = np.array(["ACTB", "GAPDH", "TP53", "MYC"])
    path = tmp_path / "padova_blind.npz"
    anchor = np.array([role(g) for g in ids])
    np.savez(path, ids=ids, gene=ids, group=ids, anchor=anchor)
    receipt = tmp_path / "padova_blind.json"
    bind = lambda: receipt.write_text(
        json.dumps(
            {"early_panel_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    )
    bind()
    assert permitted_genes(tmp_path, "padova", "early") is None
    assert permitted_genes(tmp_path, "padova", "calibration") == set(ids[anchor])
    np.savez(path, ids=ids, gene=ids, group=ids, anchor=~anchor)
    with pytest.raises(ValueError, match="changed"):
        permitted_genes(tmp_path, "padova", "calibration")
    bind()
    with pytest.raises(ValueError, match="assignment"):
        permitted_genes(tmp_path, "padova", "calibration")
