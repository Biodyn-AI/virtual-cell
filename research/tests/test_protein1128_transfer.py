import numpy as np
from scripts import protein1128_transfer as transfer


def test_slope_preserves_center_and_discount_duplicates():
    rng = np.random.default_rng(312)
    raw = rng.uniform(.25, .75, (64, 6))
    pred = dict(zip(transfer.SHIFTS, [raw] * len(transfer.SHIFTS)))
    pred['average'] = raw
    x = transfer.offsets(pred)
    assert x.shape == (64, 6, len(transfer.SHIFTS))
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x, np.zeros_like(x))


def test_penalty_keeps_weak_signals_close_to_prior():
    rng = np.random.default_rng(312)
    x = rng.normal(0., .05, (64, 6, len(transfer.SHIFTS)))
    beta = transfer.solve(x, x[:, :, 0], 1.)
    assert beta.shape == (6, len(transfer.SHIFTS))
    assert np.all((beta[:, 0] > 0) & (beta[:, 0] < 1))
    assert np.linalg.norm(transfer.solve(x, x[:, :, 0], 10.)) < np.linalg.norm(beta)
