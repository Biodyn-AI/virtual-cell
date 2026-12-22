import numpy as np
import pytest
import torch

from scripts import repeat_joint_learning as joint
from scripts.repeat_limited_learning import Limited
from scripts.repeat_sparse_distill import new_model


def test_summary_recovers_covariation_beyond_the_marker_histograms():
    rng = np.random.default_rng(42)
    x = rng.poisson(5, (80, 7)).astype(float)
    x[:, 1] = x[:, 0]
    alternative = x.copy()
    alternative[:, 1] = x[::-1, 0]
    values = torch.tensor(np.log1p(np.stack([x, alternative])))
    stats = joint.describe(values, paired=True)
    np.testing.assert_allclose(stats[0, 21:42], np.corrcoef(values[0].numpy().T)[np.triu_indices(7, 1)])
    assert stats[0, 21] == pytest.approx(1.)
    assert stats[1, 21] < .3
    univariate = joint.describe(values, paired=False)
    torch.testing.assert_close(univariate[0], univariate[1])
    torch.testing.assert_close(univariate[:, :21], stats[:, :21])
    assert torch.isfinite(joint.describe(values * 0, paired=True)).all()


def test_projection_starts_identical_and_does_not_read_reference_targets():
    torch.manual_seed(77)
    parent = Limited(new_model(), anchored=True)
    model = joint.conditioned(parent, paired=True)
    ref = torch.randint(0, 12, (2, 16, 13)).float()
    query = torch.randint(0, 7, (2, 24, 7)).float()
    with torch.no_grad():
        torch.testing.assert_close(model(ref, query), parent(ref, query), rtol=0, atol=0)
        model.base.project.adjust[-1].weight.normal_(std=.01)
        estimate = model(ref, query)
        reverse = model(ref.flip(1), query.flip(1))
        torch.testing.assert_close(estimate, reverse.flip(1), rtol=2e-5, atol=2e-6)
        assert 0 <= estimate.min() <= estimate.max() <= 1
        assert torch.diff(estimate, dim=-1).min() >= -1e-6
        features = torch.rand(2, 40, 75)
        delta = model.base.project.correction(features)
        features[:, :, 20:] = torch.randn(2, 40, 55)
        torch.testing.assert_close(delta, model.base.project.correction(features), atol=0, rtol=0)
        with pytest.raises(ValueError):
            model(ref[:, :15], query)


def test_one_step_pair_training_is_matched_and_finite():
    torch.set_num_threads(1)
    panels = {'Oxford-1': np.random.default_rng(3).poisson(1, (500, 27))}
    parent = Limited(new_model(), anchored=True)
    states = joint.train(panels, parent, 'stable', steps=1, batch=2)
    assert list(states) == ['margins', 'joint']
    for name, state in states.items():
        assert all(torch.isfinite(v).all() for v in state.values())
        joint.conditioned(parent, paired=name == 'joint').load_state_dict(state)
        assert state['base.project.adjust.2.weight'].abs().sum() > 0
