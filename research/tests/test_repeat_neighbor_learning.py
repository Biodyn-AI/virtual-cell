"""Only the seven visible markers may determine a cell's neighborhood."""
import math

import pytest
import torch

from scripts import repeat_neighbor_learning as learning


def reference(logged, local):
    """Literal leave-one-out calculations, including every tie at the cutoff."""
    n = len(logged)
    scale = logged.std(0).clamp_min(.23)
    features = []
    for i, row in enumerate(logged):
        cells = torch.cat((logged[:i], logged[i+1:]))
        values = []
        for j in range(7):
            distance = ((cells - row) / scale).square()
            distance[:, j] = 0
            d = distance.sum(-1)
            mask = d <= d.sort().values[math.ceil(.05 * (n - 1)) - 1] + 1e-5
            channel = cells[mask, j] if local else cells[:, j]
            mean = channel.mean()
            sd = channel.std(unbiased=False)
            values.append(torch.stack([mean, sd, (channel > 0).float().mean(),
                                       ((row[j] - mean) / sd.clamp_min(.23)).clamp(-4, 4)]))
        features.append(torch.stack(values))
    return torch.stack(features)


@pytest.mark.parametrize('local', [False, True])
def test_matches_literal_reference_with_ties(local):
    torch.manual_seed(26)
    rows = torch.randint(0, 3, (2, 48, 7)).double().log1p()
    rows[:, :8, :6] = 0
    rows[:, :, 5] = 0
    observed = learning.features(rows, local)
    torch.testing.assert_close(observed, torch.stack([reference(r, local) for r in rows]),
                               atol=1e-7, rtol=1e-7)
    perm = torch.randperm(48)
    torch.testing.assert_close(learning.features(rows[:, perm], local), observed[:, perm],
                               atol=1e-7, rtol=1e-7)


def test_focal_marker_cannot_choose_its_own_neighbors():
    torch.manual_seed(27)
    logged = torch.rand(2, 68, 7)
    baseline = learning.features(logged, True)
    logged[1, 2, 3] = 10
    revised = learning.features(logged, True)
    torch.testing.assert_close(baseline[0], revised[0])
    torch.testing.assert_close(baseline[1, 2, 3, :3], revised[1, 2, 3, :3])
    assert revised[1, 2, 3, 3] == 4


def test_constant_channel_and_all_distances_tied():
    rows = torch.zeros(1, 42, 7)
    rows[0, :20, 0] = 1
    stats = learning.features(rows, True)
    torch.testing.assert_close(stats[0, :, 1:], torch.zeros_like(stats[0, :, 1:]))
    torch.testing.assert_close(stats[0, 0, 0, 0], torch.tensor(19 / 41))
    torch.testing.assert_close(stats[0, -1, 0, 0], torch.tensor(20 / 41))


def test_extra_features_only_use_seven_visible_channels():
    torch.manual_seed(8)
    base = learning.initial.network()
    net = learning.augment(base, local=True)
    ref = torch.rand(2, 16, 13)
    query = torch.rand(2, 31, 7)
    with torch.inference_mode():
        torch.testing.assert_close(net(ref, query), base(ref, query), rtol=0, atol=0)
        layer = net.base.project
        layer.extra.weight.normal_()
        cells = torch.rand(2, 47, 75)
        hidden = [j for j in range(75) if j not in learning.SEEN]
        before = layer.correction(cells)
        cells[:, :, hidden] = 100
        torch.testing.assert_close(before, layer.correction(cells), rtol=0, atol=0)
        assert before.abs().sum() > 0


def test_train_one_step_and_reconstruct_both_arms():
    torch.manual_seed(85)
    panels = {'sample': torch.randint(0, 10, (300, 13)).numpy()}
    states = learning.train(panels, [1.], learning.initial.network(), 'stable', steps=1, batch=1)
    assert set(states) == {'global', 'local'}
    for key, state in states.items():
        net = learning.network(key == 'local')
        net.load_state_dict(state)
        assert net.base.project.extra.weight.abs().sum() > 0
