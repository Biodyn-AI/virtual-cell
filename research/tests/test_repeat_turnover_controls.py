import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_controls import (
    beta_mixture,
    donor_training,
    early_design,
    holdout_groups,
    local_curves,
)


def test_mixed_kinetic_law_and_monotonic_calibration():
    early = np.linspace(0.01, 0.99, 140)
    mixed = beta_mixture(early, 8)
    assert np.all((mixed >= early**4) & (mixed <= early))
    assert np.all(np.diff(mixed) > 0)
    y = 0.06 + 0.94 * np.clip((early - 0.06) / 0.94, 0, 1) ** 4
    curves = local_curves(early, y, early)
    assert np.mean(abs(curves["fitted_asymptote"] - y)) < 0.003
    assert np.mean(abs(curves["isotonic"] - y)) < 0.001


def test_masked_measured_wells_and_donor_self_exclusion():
    donor = {
        "gene": np.array(["A", "B", "C", "D", "E", "F"]),
        "early": np.tile([0.7, 0.8, 0.9], (6, 1)),
        "late": np.arange(18).reshape(6, 3) / 20,
    }
    train_x, train_y, which = donor_training(donor)
    for i, j in enumerate(which):
        if train_x[i, -1]:
            assert np.isclose(train_x[i, 3], np.median(np.delete(donor["late"][i], j)))
        assert train_y[i] == donor["late"][i, j]
    blank = {
        "gene": np.array(["A", "Z"]),
        "early": np.array([[0.91, np.nan], [0.8, 0.82]]),
        "early_rsd": np.array([np.nan, 0.1]),
    }
    out = early_design(blank, donor)
    assert out[0, 0] == 0.91 and np.isclose(out[1, 0], 0.81)
    assert list(out[:, -1]) == [1, 0]
    with pytest.raises(ValueError):
        early_design({**blank, "early": np.full((2, 2), np.nan)}, donor)
    assert (
        holdout_groups(np.array(["a", "a", "b", "b"]))[0]
        == holdout_groups(np.array(["a", "a", "b", "b"]))[1]
    )


def test_two_stage_issuance_with_no_late_leakage(tmp_path, monkeypatch):
    import repeat_turnover_controls as controls

    rng = np.random.default_rng(42)
    n = 72
    genes = np.array([f"G{i}" for i in range(n)])
    early = rng.uniform(0.25, 0.97, (n, 3))
    np.savez(tmp_path / "neurons.npz", gene=genes, early=early, late=early**3)
    role = np.arange(n) % 2 == 0
    target = rng.uniform(0.2, 0.99, (n, 4))
    array = {
        "ids": genes,
        "group": genes,
        "gene": genes,
        "early": target,
        "early_rsd": np.std(target, 1),
        "anchor": role,
    }
    for site in ("dalian", "munich"):
        np.savez(tmp_path / f"{site}_blind.npz", **array)

    def substitute(x, y, q, groups, weights, device):
        return {
            "mean": np.full(len(q), np.mean(y)),
            "median": np.full(len(q), np.median(y)),
        }

    monkeypatch.setattr(controls, "tabicl", substitute)
    controls.run(tmp_path, "dalian", "primary", None, "cpu", numeric_only=True)
    numeric = tmp_path / "controls/dalian_primary_numeric.npz"
    controls.run(tmp_path, "dalian", "primary", None, "cpu", numeric=numeric)
    with pytest.raises(FileNotFoundError):
        controls.run(tmp_path, "dalian", "secondary", None, "cpu")
    controls.run(tmp_path, "munich", "primary", None, "cpu")
    late = target**3
    np.savez(tmp_path / "dalian_local.npz", **array, late_cal=late)
    with pytest.raises(ValueError, match="Held 24-hour"):
        controls.run(tmp_path, "dalian", "secondary", None, "cpu")
    late[~role] = np.nan
    np.savez(tmp_path / "dalian_local.npz", **array, late_cal=late)
    controls.run(tmp_path, "dalian", "secondary", None, "cpu")
    with np.load(tmp_path / "controls/dalian_secondary.npz") as final:
        assert set(final["anchors"]) == set(genes[role]) and set(final["ids"]) == set(
            genes[~role]
        )
        assert "calibrated_foundation_blend" in final["names"]
        assert len(set(final["names"])) == len(final["names"])
        assert np.isfinite(final["values"]).all()
