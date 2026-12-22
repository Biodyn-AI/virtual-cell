import numpy as np
import torch

from scripts import repeat_capture_learning as learning


def test_visible_inputs_are_independent_of_hidden_counts():
    torch.manual_seed(10)
    cells = torch.randint(0, 100, (8, 256, 13)).float()
    seed = torch.get_rng_state()
    views = learning.simulate(cells)
    altered = cells.clone()
    altered[:, 16:, 7:] += 54
    torch.set_rng_state(seed)
    other = learning.simulate(altered)
    for name in ('mild', 'stress'):
        np.testing.assert_array_equal(views[name][:, :, :7], other[name][:, :, :7])
        np.testing.assert_array_equal(views[name][:, :16], other[name][:, :16])
        assert (views[name] >= 0).all()
        assert views[name].equal(views[name].round())


def test_stressed_rows_have_more_zeros_and_are_paired_by_specimen():
    torch.manual_seed(4)
    cells = torch.full((96, 256, 13), 12.)
    views = learning.simulate(cells)
    identical = (views['stress'] == views['mild']).all(-1).all(-1)
    assert 20 < identical.sum() < 76
    impaired = views['stress'][~identical]
    assert (impaired == 0).float().mean() > .1
    assert impaired.mean() < .4 * cells.mean()


def test_additional_cohorts_get_one_eleventh_mass_each():
    prior = dict(zip(['Oxford-a', 'NIH-a'], [np.ones((512, 27))] * 2))
    extra = {'MGB-a': np.ones((256, 13)), 'MGB-b': np.ones((256, 13)),
             'HCC-a': np.ones((256, 13))}
    groups, mass = learning.combine(prior, extra)
    assert all(v.shape[1] == 13 for v in groups.values())
    np.testing.assert_allclose(mass, [.25, .25, .125, .125, .25])


def test_finetune_from_matched_weights_changes_both():
    torch.set_num_threads(1)
    torch.manual_seed(2)
    raw = {'a': np.random.default_rng(42).poisson(1, (640, 13))}
    parent = learning.network()
    states = learning.train(raw, [1.], parent, 'stable', steps=1, batch=2)
    assert set(states) == {'mild', 'stress'}
    for state in states.values():
        assert all(v.isfinite().all() for v in state.values())
        assert any(not value.equal(parent.state_dict()[k]) for k, value in state.items())
