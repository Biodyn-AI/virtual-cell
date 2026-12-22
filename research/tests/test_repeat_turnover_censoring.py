from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_censoring import channel_features


def test_absent_new_channel_and_scale_invariance():
    early = np.array([[0.80, 0.75], [0.50, 0.50], [np.nan, 0.50], [0.66, 0.66]])
    old = np.array([[400, 300], [100, 100], [400, 100], [200, 200]], float)
    new = np.array([[100, 100], [100, 100], [0, 100], [100, 100]], float)
    x, q = channel_features(early, old, new)
    y, r = channel_features(early, old * 21, new * 21)
    np.testing.assert_allclose(x, y)
    np.testing.assert_allclose(q, r)
    assert q[2] > 0.5 and q[2] < 1
    assert q[0] == 0.775


def test_both_channels_missing_preserves_reported_fraction():
    early = np.array([[0.3, np.nan], [0.4, 0.4]])
    old = np.zeros_like(early)
    new = np.zeros_like(early)
    x, q = channel_features(early, old, new)
    np.testing.assert_allclose(q, [0.3, 0.4])
    assert np.isfinite(x).all()


def test_channel_alignment_uses_timed_model_gene_case_and_rejects_collisions():
    import pytest
    from repeat_turnover_censoring import gene_order

    assert gene_order(["C14orf166", " MYC "], ["MYC", "C14ORF166"]) == [1, 0]
    with pytest.raises(ValueError, match="collision"):
        gene_order(["C14orf166", "C14ORF166"], ["C14ORF166"])
