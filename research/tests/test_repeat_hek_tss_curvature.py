import numpy as np

from repeat_hek_tss_curvature import correction_controls, permutation_maes


def test_control_preserves_group_mean_and_uses_gene_specific_exposure():
    base = np.array([0.1, 0.2, 0.1, 0.2])
    start = np.array([0.2, 0.4, 0.4, 0.8])
    gain = np.array([0.01, 0.03, 0.02, 0.08])
    groups = np.array([0, 0, 1, 1])
    pred = correction_controls(base, start, gain, groups)
    np.testing.assert_allclose(pred["group"], base+start*[0.02, 0.02, 0.05, 0.05])
    y = base+start*gain
    drawn = permutation_maes(base, start, gain, groups, y, 64, 32)
    assert drawn.min() == 0
    assert drawn.max() > 0
    assert len(set(np.round(drawn, 12))) == 4
