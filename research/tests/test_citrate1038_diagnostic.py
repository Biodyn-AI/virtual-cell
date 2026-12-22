import numpy as np
from scripts import citrate1038_diagnostic as diagnostic


def test_ties_and_crossings():
    start = np.array([[0., .2, -.2], [.1, -.1, 0.]])
    end = np.array([[.15, -.1, -.05], [.3, -.3, 0.]])
    slope = diagnostic.reduction(start, end)
    np.testing.assert_allclose(slope, [.15, -.2], atol=1e-14)
    zero = diagnostic.reduction(start, start)
    assert np.all(zero == 0.)


def test_common_step_bound_including_repeated_people():
    rng = np.random.default_rng(1284)
    d = np.array([4, 4, 1, 2, 2])
    start = rng.normal(size=(5, 6))
    start[0, :3] = 0.
    end = rng.normal(size=(5, 6))
    W = rng.dirichlet(np.ones(3), 51)
    previous = rng.uniform(size=51)
    mean = lambda arr: W @ np.array([arr[d == i].mean() for i in [1, 2, 4]])
    initial = mean(abs(start).sum(1)/2)
    slope, limit = diagnostic.bound(d, start, end, W, previous)
    for t in np.linspace(0., 1., 51):
        loss = mean(abs(start+t*(end-start)).sum(1)/2)
        assert np.all(previous-loss <= limit+1.e-12)
        assert np.all(initial-loss <= t*slope+1.e-12)
    loss = mean(abs(start+1.e-7*(end-start)).sum(1)/2)
    np.testing.assert_allclose((initial-loss)*1.e7, slope, atol=1.e-7)


def test_output_exact_draws_and_omissions():
    values = np.arange(1+8+65536+3, dtype=float)
    freq = np.array([2, 3, 5])
    summary = diagnostic.summary(values, 8, freq)
    assert summary['point'] == 0.
    assert summary['omissions'] == list(range(1, 9))
    assert summary['intervals']['exact']['lower975'] == values[-3]
    assert summary['intervals']['exact']['upper975'] == values[-1]
    assert summary['intervals']['65536']['lower95'] == np.quantile(values[9:-3], .025)
