import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_resampled_physical_targets_are_gene_medians_even_with_missing_harvests():
    from repeat_turnover_multichemistry_score import physical_target

    obs = np.array([[0.1, 0.2, 1.0], [np.nan, 0.5, np.nan], [np.nan, np.nan, np.nan]])
    np.testing.assert_allclose(
        physical_target(obs, [0, 1, 2]), [0.2, 0.5, np.nan], equal_nan=True
    )
    np.testing.assert_allclose(
        physical_target(obs, [0, 0, 2]), [0.1, np.nan, np.nan], equal_nan=True
    )


def test_donor_stratification_preserves_both_cohorts_and_is_reproducible():
    from repeat_turnover_multichemistry_score import donor_draws

    keys = np.array(["A", "B", "A", "B", "A"])
    samples = donor_draws(keys, 33, np.random.default_rng(42))
    assert samples.shape == (33, 5)
    assert np.all((keys[samples] == "B").sum(1) == 2)
    assert len(np.unique(samples, axis=0)) > 3


def test_empty_release_cannot_open_native_late_measurements(tmp_path):
    import json
    from repeat_turnover_multichemistry_score import verify_release

    (tmp_path / "release.json").write_text(json.dumps({"sites": {}, "sha256": {}}))
    with pytest.raises(ValueError):
        verify_release(tmp_path)
