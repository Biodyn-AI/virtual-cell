import pytest
import torch

from scripts.repeat_viability_scale import transform


def test_paired_scaling_changes_both_sides_before_capping():
    inputs = torch.tensor([[[1., 0.2, 0.]], [[1.5, 0., -0.5]]])
    targets = inputs + .1
    scale = torch.tensor([2., .5]).reshape(2, 1, 1)
    cap = torch.tensor([True, False]).reshape(2, 1, 1)
    x, y = transform(inputs, targets, scale, 1/scale, cap, 'shared_scale')
    torch.testing.assert_close(x, torch.tensor([[[1., .4, 0.]], [[.75, 0., -.25]]]))
    torch.testing.assert_close(y, torch.tensor([[[1., .6, .2]], [[.8, .05, -.2]]]))
    torch.testing.assert_close(inputs[0, 0], torch.tensor([1., .2, 0.]))


def test_controls_keep_their_assigned_side():
    x = torch.tensor([1.2, .4])
    y = torch.tensor([1.1, .2])
    gain = torch.tensor([2., .5])
    cap = torch.tensor([True, False])
    second = torch.tensor([.1, 1.])
    for key, expected_x, expected_y in [
            ('clean', x, y), ('input_scale', [1., .2], y), ('gain_only', [2.4, .2], [2.2, .1]),
            ('cap_only', [1., .4], [1., .2]), ('separate_scale', [1., .2], [.11, .2])]:
        a, b = transform(x, y, gain, second, cap, key)
        torch.testing.assert_close(a, torch.as_tensor(expected_x))
        torch.testing.assert_close(b, torch.as_tensor(expected_y))
    with pytest.raises(ValueError):
        transform(x, y, gain, second, cap, 'incomplete')
