import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_sparse_growth_archive import CANDIDATES
from repeat_sparse_growth_seal import blends, weighted_mae


def test_six_designated_models_include_component_ablations():
    n = 2
    a = np.ones(n)
    v = {
        k: a * i
        for i, k in enumerate(
            (
                "kinetics_and_direct_ridge",
                "kinetic_ridge_and_huber",
                "vehicle_density_24.0",
                "tabicl/direct/median",
                "same_drug_archive",
                "tabicl/residual/median",
                "tabdpt/direct/median",
            )
        )
    }
    orig = dict(v)
    blends(v)
    assert set(CANDIDATES) <= set(v)
    np.testing.assert_equal(
        v["native_and_tabicl"],
        (orig["vehicle_density_24.0"] + orig["tabicl/direct/median"]) / 2,
    )
    np.testing.assert_equal(
        v["mixed_with_tabdpt"],
        (v["mixed_native_analog"] + orig["tabdpt/direct/median"]) / 2,
    )


def test_dose_and_background_averages_differ_from_per_row_average():
    losses = np.array([[0.0], [0.0], [3.0], [6.0]])
    assert np.isclose(
        weighted_mae(
            losses, np.array(["p", "p", "p", "q"]), np.array(["a", "a", "b", "a"])
        )[0],
        3.75,
    )


def test_canonical_features_require_identical_raw_histories_for_sequence(tmp_path):
    import pytest
    from repeat_sparse_growth_seal import audit_canonical

    for folder in (tmp_path / "features", tmp_path / "canonical/features"):
        folder.mkdir(parents=True)
        for fold in ("external", "Vanderbilt", "Boston region", "Düsseldorf"):
            np.savez(folder / (fold + ".npz"), ids=["a"], query=[[1.0]], count48=[2.0])
    np.savez(
        tmp_path / "canonical/features/external.npz",
        ids=["a"],
        query=[[3.0]],
        count48=[2.0],
    )
    assert audit_canonical(tmp_path)["external"]["changed_arrays"] == ["query"]
    np.savez(
        tmp_path / "canonical/features/external.npz",
        ids=["a"],
        query=[[3.0]],
        count48=[5.0],
    )
    with pytest.raises(ValueError, match="observable"):
        audit_canonical(tmp_path)
