"""Paired changes of reporting scale for historical viability training."""
import torch


def transform(x, y, gain, other, cap, key):
    """Treat gain as a plate-wide multiplier and clipping as a separate reporting decision."""
    if key == 'clean':
        return x, y
    if key not in ('shared_scale', 'input_scale', 'separate_scale', 'gain_only', 'cap_only'):
        raise ValueError('Unknown scale control')
    if key != 'cap_only':
        x = x*gain
        if key != 'input_scale':
            y = y*(other if key == 'separate_scale' else gain)
    if key != 'gain_only':
        x = torch.where(cap, x.clamp_max(1.), x)
        if key != 'input_scale':
            y = torch.where(cap, y.clamp_max(1.), y)
    return x, y


def augment(x, y, key):
    """Draw the same four random arrays for every arm, even if an arm ignores some."""
    shape = (len(x), 1, 1)
    active = torch.rand(shape, device=x.device) < .5
    cap = torch.rand(shape, device=x.device) < .5
    gain, other = torch.exp(torch.randn((2, *shape), device=x.device)*.10*active)
    return transform(x, y, gain, other, cap, key)
