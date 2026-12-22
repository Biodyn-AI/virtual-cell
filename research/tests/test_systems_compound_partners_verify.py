import numpy as np
from scripts import systems_compound_partners_verify as v
from scripts import systems_compound_partners as m


def test_replay_dense_covariance_and_missing_signal_matches_reduced_system():
    d = np.array([3,5,6,6,9,10,10])
    rng = np.random.default_rng(42)
    z = [rng.dirichlet(np.ones(c),size=12) for c in (3,4,4,5,4)]
    z[1][10] = [1.,0.,0.,0.]
    for j in (0,1,2):
        a,b = m.predict(d,z,j)
        q,r = v.reconstruct(d,z,j)
        np.testing.assert_equal(b,r)
        np.testing.assert_allclose(a,q,atol=1.e-12,rtol=0.)


def test_seven_controls_are_additional_to_all_earlier_comparisons():
    assert len(set(v.LABELS))==61
    assert v.LABELS[52]=='transport1002' and v.LABELS[60]=='partners1006'
    assert list(v.GROUPS['controls'])==list(range(53,60))
