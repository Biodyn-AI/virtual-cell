import numpy as np
from scripts import live1134


def test_flux_is_invariant_to_translation_and_rotation():
    rng = np.random.default_rng(16)
    xy = rng.normal(size=(11, 2))
    velocity = rng.normal(size=(11, 5, 2))
    x = rng.normal(size=(11, 26))
    a = live1134.features(xy, x, velocity)
    b = live1134.features((xy+10)[:, ::-1], x, velocity[:, :, ::-1])
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(x, a[:, :26])
    assert np.isfinite(live1134.features(xy[:1], x[:1], velocity[:1])).all()


def test_expansion_is_signed_and_motion_identifies_a_field_drift():
    xy = np.array([[0., 0.], [1., 0.]])
    u = np.repeat(xy[:, None, :], 5, axis=1)
    x = np.zeros((2, 26))
    out = live1134.features(xy, x, u)
    assert np.all(out[:, 26] > 0)
    assert np.all(live1134.features(xy, x, -u)[:, 26] < 0)
    np.testing.assert_allclose(live1134.features(xy, x, u*0+1)[:, 26], 0)


def test_late_files_and_no_field_leakage():
    for key in ['Raw_CTRL_R1', 'Raw_MYO10_Collagen_R2', 'C-02']:
        early = live1134.schedule(key, False)
        assert len(early) == 13
        if key.startswith('Raw'):
            late = live1134.schedule(key, True)
            assert min(late) == 39 and max(late) == 75
            assert not set(late).intersection(early)
