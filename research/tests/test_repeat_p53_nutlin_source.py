import numpy as np
from repeat_p53_nutlin_source import certified


def test_certificate_never_calls_an_interpolated_or_constant_padded_center_observed():
    rng = np.random.default_rng(42)
    positions = np.array([4, 8, 15, 17, 26, 34, 41])
    traces = np.stack([np.interp(np.arange(51), positions, rng.normal(size=len(positions))) for _ in range(10)])
    allowed = np.isin(np.arange(1, 50), positions)
    observed = certified(traces[:, :-2], traces[:, 1:-1], traces[:, 2:])
    assert not observed[:, ~allowed].any()
    assert observed[:, allowed].all()
