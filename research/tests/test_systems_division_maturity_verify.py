import numpy as np
from scripts import systems_division_maturity as m
from scripts import systems_division_maturity_verify as check


def test_replay_with_imbalanced_recording_sizes_and_different_samples_per_period():
    rng = np.random.default_rng(16)
    samples = []
    terms = {}
    for i in range(3):
        n = 36*(i+1)
        fields = rng.integers(0,4,n)
        h = rng.choice([24,26,34,40,44],n)
        x = rng.normal(size=(n,35))
        y = rng.normal(size=n)
        samples.append((fields,h,[(x,y)]))
        for mode in ('local','global','joint','early','pooled','late','constant'):
            a = x[:,:5] if mode=='constant' else x
            w = m.weights(fields,h,mode)
            terms.setdefault(mode,[]).append(m.moments(a,y,w))
    for mode,t in terms.items():
        fit = m.learn(t,mode)
        expected = np.zeros((3,35))
        expected[:,:fit.shape[1]] = fit
        np.testing.assert_allclose(check.direct(samples,mode,0),expected,rtol=0.,atol=1.e-12)


def test_coefficient_maps_are_identifiable_for_single_panel_fits():
    z = check.matrix('local',0,4)
    np.testing.assert_equal(z.shape,(4,12))
    np.testing.assert_equal(z[:,:4],np.eye(4))
    np.testing.assert_equal(z[:,4:],0.)
    np.testing.assert_equal(check.matrix('global',2,4),np.eye(4))
