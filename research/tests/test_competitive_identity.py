from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


def test_ties_have_average_rank_and_an_exact_match_ranks_first():
    from competitive_identity import rank

    np.testing.assert_array_equal(rank(np.eye(4)), np.ones(4))
    np.testing.assert_array_equal(rank(np.ones((4, 4))), np.full(4, 2.5))


def test_latent_alignment_recovers_permuted_features_in_new_examples():
    from competitive_identity import fit_space, similarities

    rng = np.random.default_rng(312)
    x = rng.normal(size=(100, 12))
    rotate = np.linalg.qr(rng.normal(size=(12, 12)))[0]
    y = x @ rotate
    state = fit_space(x[:70], y[:70])
    sim = similarities(state, x[70:], y[70:])['cca_16']
    assert np.mean(sim.argmax(axis=1) == np.arange(30)) > 0.95


def test_anonymous_ranking_uses_only_supplied_candidates_and_aligned_features():
    from competitive_identity import fit_space, anonymous_scores

    rng = np.random.default_rng(1407)
    train = rng.normal(size=(24, 8))
    source = rng.normal(size=(5, 8))
    mapping = fit_space(train, train)
    scores = anonymous_scores(mapping, 'local_centered', source, train, source[3])
    assert scores.shape == (5,)
    assert np.argmax(scores) == 3
