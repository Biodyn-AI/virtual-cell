import numpy as np

from repeat_rna_rate_weight import adjusted_pool


def test_transport_removes_rate_dependence_at_fixed_effective_depth():
    rng = np.random.default_rng(42)
    rates = rng.normal(-1., .4, (60, 2))
    depth = np.exp(rng.normal(6., .3, (60, 2)))
    # This synthetic assay's reported SE changes with rate even at fixed depth.
    se = np.exp(-.8*rates) / np.sqrt(depth)
    inputs = np.stack([rates, depth, se], axis=2)
    pred, audit = adjusted_pool(inputs[:40], inputs[40:], 2., 'no_floor')
    expected = np.sum(rates[40:]*depth[40:], axis=1)/depth[40:].sum(axis=1)
    np.testing.assert_allclose(pred, expected)
    np.testing.assert_allclose(audit['rate_slope'], -.8)
    swapped, _ = adjusted_pool(inputs[:40, ::-1], inputs[40:, ::-1], 2., 'adjusted')
    ordinary, _ = adjusted_pool(inputs[:40], inputs[40:], 2., 'adjusted')
    np.testing.assert_allclose(swapped, ordinary)
