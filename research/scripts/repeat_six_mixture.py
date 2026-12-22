"""Calibrate confidence and combine joint and direct readouts without one input marker."""
import numpy as np

from scripts import repeat_pattern_issue as issue
from scripts import repeat_pattern_predict as original
from scripts.repeat_pattern_target import BITS, normalize, product
from scripts.repeat_surface_fusion import simplex


ARMS = ('original', 'sampled', 'integrated')
READOUTS = ('pattern', 'direct_pattern')
BASE = [arm + '_' + key + suffix for arm in ARMS for key in READOUTS
        for suffix in ('', '_soft', '_sharp')] + ['empirical']


def load(parent, folder):
    networks, teachers = original.load(parent)
    branches = {k: [] for k in ARMS[1:]}
    for mode in issue.model.MODES:
        states, _ = issue.model.checkpoint(folder / (mode + '_six.pt'))
        if set(states) != set(branches):
            raise ValueError('Different supervision comparisons')
        for key in branches:
            net = issue.model.Pattern()
            net.load_state_dict(states[key])
            branches[key].append(net.eval())
    return dict(original=networks, **branches), teachers


def bank(heads, observed):
    laws = {}
    for arm in ARMS:
        for key in READOUTS:
            name = arm + '_' + key
            p = heads[arm][key]
            laws[name] = p
            laws[name + '_soft'] = normalize(p**.8)
            laws[name + '_sharp'] = normalize(p**1.2)
    empirical = np.bincount(observed, minlength=64) / len(observed)
    laws['empirical'] = np.broadcast_to(empirical, laws[BASE[0]].shape)
    for arm in ARMS:
        laws[arm + '_factorized'] = heads[arm]['factorized']
    laws['independent'] = heads['original']['independent']
    return laws


def forecasts(state, sample):
    """The absent input stays zero in every query and reference."""
    if sample['x'][:, 4].any() or sample['query'][:, 4].any():
        raise ValueError('CD69 must be masked')
    branches, teachers = state
    cut = issue.target.thresholds(sample['y'])
    arrays = issue.arrays(sample)
    heads = {key: issue.predict(nets, teachers, *arrays, cut) for key, nets in branches.items()}
    return bank(heads, issue.target.codes(sample['y'], cut))


def gram(laws, codes):
    residual = np.stack([laws[k] for k in BASE]) - np.eye(64)[codes]
    flat = residual.reshape(len(BASE), -1)
    return flat @ flat.T / len(codes)


def fit(grams, exclude=None):
    if exclude is not None and exclude not in grams:
        raise ValueError('Unknown omitted cohort')
    training = [np.mean(rows, axis=0) for site, rows in grams.items() if site != exclude]
    if not training:
        raise ValueError('No training studies')
    return simplex(np.mean(training, axis=0) + .0001 * np.eye(len(BASE)))


def apply(laws, weights):
    weights = np.asarray(weights)
    if (weights.shape != (len(BASE),) or not np.isfinite(weights).all()
            or weights.min() < 0 or abs(weights.sum()-1) > 1e-10):
        raise ValueError('Invalid mixture weights')
    stack = normalize(sum(w * laws[k] for w, k in zip(weights, BASE, strict=True)))
    return dict(**laws, recombined=product((stack @ BITS).clip(0, 1)), stack=stack)
