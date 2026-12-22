import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_dry_mass_design import label_roles, balanced_reference, select_mixture


def test_receiving_labels_require_named_calibration_track_and_complete_roles():
    e = pd.DataFrame(
        {"track_id": ["g", "h"], "role": ["calibration", "test"], "mass4": [4.0, 8.0]}
    )
    targets = pd.DataFrame({"track_id": ["g"], "mass_at_4h": [8.0]})
    y = label_roles(e, targets)
    np.testing.assert_allclose(y, [1, np.nan], equal_nan=True)
    with pytest.raises(ValueError, match="held"):
        label_roles(e, pd.DataFrame({"track_id": ["h"], "mass_at_4h": [4.0]}))


def test_history_subset_uniform_across_dates_is_deterministic_under_reordering():
    f = pd.DataFrame(
        {
            "site": ["h"] * 6,
            "acquisition": ["A"] * 3 + ["B"] * 3,
            "track_id": list("abcdef"),
        }
    )
    selection = balanced_reference(f, np.arange(6), 4)
    other = balanced_reference(f, np.arange(6)[::-1], 4)
    assert f.iloc[selection].acquisition.value_counts().to_dict() == {"A": 2, "B": 2}
    assert sorted(selection) == sorted(other)


def test_locked_calibration_mix_uses_support_and_improves_true_out_of_fold_loss():
    n = 48
    y = np.linspace(-0.15, 0.12, n)
    pred = np.stack([y + 0.08, y + 0.01, y - 0.01], axis=1)
    w = select_mixture(y, pred, np.ones(n) / n)
    assert np.isclose(sum(w), 1)
    assert np.average(abs(pred @ w - y)) < 0.0101


def test_source_roles_are_explicit_and_never_admit_other_york_arm(tmp_path):
    from repeat_dry_mass_design import source_rows

    f = pd.DataFrame(
        {
            "track_id": ["a", "b", "c"],
            "arm": ["treated", "untreated", "untreated"],
            "role": ["calibration", "calibration", "held"],
            "mass4": [10.0, 6.0, 4.0],
            "drug": ["dox", "none", "none"],
        }
    )
    f.to_csv(tmp_path / "early.csv", index=False)
    pd.DataFrame({"track_id": ["a", "b"], "mass_at_4h": [5.0, 12.0]}).to_csv(
        tmp_path / "calibration.csv", index=False
    )
    r = source_rows("York", tmp_path, "untreated")
    assert r.track_id.tolist() == ["b", "c"]
    np.testing.assert_allclose(r.label, [1.0, np.nan], equal_nan=True)
