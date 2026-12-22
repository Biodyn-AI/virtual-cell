"""Estimate the value of other donors' errors on disjoint reference cells only."""
import numpy as np


def partition(people, fold):
    """Withhold entire participants before building either retrieval or training data."""
    if people < 4 or fold not in range(4):
        raise ValueError('Require at least four participants and a fold from zero to three')
    order = np.arange(people)
    return order[order % 4 != fold], order[order % 4 == fold]


def held_rows():
    """Each example is a target once and a context row in the other three episodes."""
    groups = np.arange(128).reshape(4, 32)
    return np.stack([np.delete(groups, i, axis=0).ravel() for i in range(4)]), groups


def coefficients(control, matched, truth):
    """Minimize reference rank error on the segment from control to matched predictions."""
    if (control.ndim != 3 or control.shape[1:] != (128, 6) or not len(control)
            or any(t.shape != control.shape or not (t.min() >= 0 and t.max() <= 1)
                   for t in (control, matched, truth))):
        raise ValueError('Expected aligned finite reference ranks in [0, 1]')
    difference = matched - control
    signal = ((truth - control) * difference).sum(axis=(0, 1))
    energy = np.square(difference).sum(axis=(0, 1))
    markers = np.divide(signal, energy, out=np.zeros_like(signal, dtype=float), where=energy>0)
    shared = signal.sum()/energy.sum() if energy.sum() else 0.
    return float(np.clip(shared, 0., 1.)), markers.clip(0., 1.)
