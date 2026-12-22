import numpy as np

from repeat_rna_three_clock import assay_fit
from repeat_rna_washout_history import retention


def test_profile_recovers_known_clearance_and_preserves_or_improves_original():
    from repeat_hek_clearance_profile import clearance_profile

    rate = np.linspace(.035, .3, 80)
    scale, clearance = 1.65, .48
    levels = np.column_stack([.15*retention(t, rate*scale, clearance) for t in (0, 2, 4)])
    depth = np.full(levels.shape, 3_000_000)
    counts = np.stack([np.rint(depth*levels).astype(int), depth], axis=-1)
    original = assay_fit(counts, rate, 2.)
    profile = clearance_profile(counts, rate, 2., scale_points=13, clearance_points=15)
    assert np.linalg.norm(profile['residual']) <= np.linalg.norm(original[2])+1e-12
    np.testing.assert_allclose(profile['scale'], scale, rtol=.025)
    np.testing.assert_allclose(profile['clearance'], clearance, rtol=.025)
    assert len(profile['profile']) == 15
    assert profile['residual_rms'] < .00001
