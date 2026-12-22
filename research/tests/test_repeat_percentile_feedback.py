import numpy as np
import pytest

from scripts.repeat_percentile_feedback import blocks, feedback, peer_maps


def test_no_self_comparison_and_constant_features():
    # Removing a self-tie maps three untied empirical midranks to 0, .5 and 1.
    counts = np.tile(np.arange(3)[:, None], (1, 6))
    direct = (counts+.5)/3
    x = blocks(counts, direct, direct)
    assert [a.shape for a in x] == [(3,6)]*4 + [(3,36), (3,6)]
    np.testing.assert_allclose(x[2], x[0])
    assert np.count_nonzero(x[3]) == 0
    assert all(np.isfinite(a).all() for a in blocks(counts*0, direct*0, direct*0))
    with pytest.raises(ValueError):
        blocks(counts[:1], direct, direct)


def test_removing_focal_subject_matches_explicit_fit_even_with_extreme_errors():
    rng = np.random.default_rng(358)
    x = rng.normal(size=(5, 128, 6))
    y = rng.normal(size=x.shape)
    own, other = peer_maps(x, y)
    for i in range(len(x)):
        for labels, obtained in [([i], own[i]), (np.delete(np.arange(5), i), other[i])]:
            design = x[labels].reshape(-1,6)
            truth = y[labels].reshape(-1,6)
            penalty = np.eye(6)*np.sqrt(.25*len(design))
            expected = np.linalg.lstsq(np.vstack([design,penalty]),
                                       np.vstack([truth,np.zeros_like(penalty)]),rcond=None)[0]
            np.testing.assert_allclose(obtained,expected,atol=1e-12)
    y[0] += 1000
    np.testing.assert_allclose(peer_maps(x,y)[1][0], other[0],atol=1e-12)


def test_zero_errors_produce_zero_directions_and_shuffle_is_deterministic():
    rng = np.random.default_rng(323)
    x = rng.integers(30, size=(3,128,6))
    p = rng.random((3,128,6))
    held = np.stack((p,p,p,p),axis=1)
    queries = [(r, t, t) for r,t in zip(x,p,strict=True)]
    assert all(not np.any(q) and q.shape == (128,6,12) for q in feedback(x,held,queries))
    held[:,3] = 1-p
    shuffled = feedback(x,held,queries,shuffle=32301)
    np.testing.assert_array_equal(shuffled, feedback(x,held,queries,shuffle=32301))
    assert not np.allclose(shuffled,feedback(x,held,queries))
    with pytest.raises(ValueError):
        feedback(x,held,queries[:1])
