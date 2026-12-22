import numpy as np
import pytest

from scripts.score1114 import without_cellarity, evaluate, read_locked
from scripts.learn1113 import candidate_covariances
from scripts.transfer1096 import digest


def test_ablation_is_independent_of_new_training_program():
    identity = np.eye(4)
    past = [identity * i for i in range(1, 4)]
    for extra in (identity, 1000 * identity):
        ordered = candidate_covariances(identity, identity, past, extra)
        reduced = without_cellarity(ordered)
        assert list(reduced) == ['latent', 'direction', 'historical', 'all_sources', 'joint', 'conservative']
        assert np.allclose(reduced['all_sources'], 2.5 * identity)
        assert np.allclose(reduced['joint'], 1.75 * identity)


def test_integrity_guard(tmp_path):
    path = tmp_path / 'record.npy'
    np.save(path, np.arange(3))
    expected = digest(path)
    np.testing.assert_equal(read_locked(path, expected), np.arange(3))
    np.save(path, np.arange(4))
    with pytest.raises(ValueError):
        read_locked(path, expected)


def test_unequal_strata_and_programs_keep_equal_weights():
    y = np.array([[-1., 1., np.nan], [1., -1., np.nan]])
    def block(delta):
        return y, {'zero': np.zeros_like(y), 'opposite': np.zeros_like(y) + 2, 'adapt_0.05': y + delta}
    blocks = {'A': {'small': block(1.), 'other': block(3.)}, 'B': {'odd': block(2.)}}
    for program in blocks.values():
        for _, models in program.values():
            for estimate in models.values():
                estimate[:, -1] = 123.
    report = evaluate(blocks)
    assert report['pooled']['mse'] == 4.5
    assert report['pooled']['best_mse'] == 1.
    assert report['pooled']['controls'] == 11
    assert report['pooled']['retrieval'] == 1.
    assert report['programs']['A']['mse'] == 5.
    assert report['pooled']['best_mse_retrieval'] == 0.5
