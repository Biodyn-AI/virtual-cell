from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from superiority_carbon import encode_pool, decode_pool, fit_mixture, stack_for_profiles

BLOCKS = {"a":slice(0, 3), "b":slice(3, 5)}


def test_label_fraction_and_distribution_round_trip():
    x = np.array([[.4,.15,.45,.8,.2],[.93,.035,.035,.1,.9]])
    np.testing.assert_allclose(decode_pool(encode_pool(x, BLOCKS), BLOCKS), x, atol=1e-10)


def test_convex_calibration_uses_history_and_recovers_known_source():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(38, 4))
    b = rng.normal(size=(38, 4))
    w = fit_mixture(np.stack((a, b)), .25*a+.75*b, np.ones(38))
    np.testing.assert_allclose(w, [.25,.75], atol=0.01)


def test_block_weights_preserve_probability_mass():
    a = np.tile([.3,.3,.4,.7,.3], (4,1))
    b = np.tile([.5,.4,.1,.2,.8], (4,1))
    p = stack_for_profiles(np.stack([a,b]), {'a':np.array([.3,.7]),'b':np.array([.8,.2])}, BLOCKS)
    np.testing.assert_allclose(p[:,:3].sum(1),1)
    np.testing.assert_allclose(p[:,3:].sum(1),1)
