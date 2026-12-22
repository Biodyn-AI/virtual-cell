import numpy as np
from scripts import glutamine1130 as trial


def test_branch_weights_and_atom_loss():
    x = np.c_[np.eye(5)[[3, 4, 0]], np.eye(6)[[5, 5, 2]]]
    m, glutamate = trial.priors(x, 'malate')
    np.testing.assert_array_equal(m, x[:, :5])
    np.testing.assert_allclose(glutamate[2], [0, .4, .6, 0, 0])
    c, _ = trial.priors(x, 'citrate')
    np.testing.assert_array_equal(c[:2], np.eye(7)[[5, 4]])
    np.testing.assert_array_equal(c[2], [.5, 0, .5, 0, 0, 0, 0])


def test_exclude_institution_and_split_combined_signal():
    blocks = {sid: (np.zeros((1, 11)), np.zeros((1, 7)), np.array([0]))
              for sid in trial.STUDIES}
    for task in ('citrate', 'malate'):
        training = trial.sources(blocks, 'Mayo', task)
        assert not any(trial.STUDIES[sid][0] == 'Mayo' for sid in training)
        assert ('ST000147' in training) == (task == 'malate')
        weights = trial.weights(training)
        np.testing.assert_allclose(sum(w.sum() for w in weights.values()), 1)
        np.testing.assert_allclose(weights['ST002586'].sum() * 2, weights['ST004411'].sum())


def test_complete_profile_without_target_total():
    rng = np.random.default_rng(77)
    for task, bins in [('malate', 5), ('citrate', 7)]:
        x = np.c_[rng.dirichlet(np.ones(5), 10), rng.dirichlet(np.ones(6), 10)]
        y = rng.dirichlet(np.ones(bins), 10)
        bank = trial.predict(x, y, np.full(10, .1), x[:3], task)
        for array in bank.values():
            assert array.shape == (3, bins) and array.min() >= 0.
            np.testing.assert_allclose(array.sum(1), 1.)


def test_native_channel_maps():
    assert trial.keys('ST002586', 'aspartate')[-1] == 'AsparticM+4'
    assert trial.keys('ST000504', 'glutamate')[3] == 'Glutamate istopomer M+3'
    assert trial.keys('ST004411', 'aspartate')[0] == 'aspartate_C4H7NO4_C12 PARENT_13C'
    assert trial.keys('ST000147', 'citrate')[0] == 'Citrate or Isocitrate'
