"""Additional direct pattern competitors, preserving the original field and nominee."""
from itertools import combinations

import numpy as np

from scripts.repeat_pattern_target import BITS, product


ENGINES = ('joint_kumo', 'joint_tabdpt', 'joint_tabicl', 'joint_cytovi')


def smooth(predictions, observed):
    if (set(predictions) != set(ENGINES) or observed.shape != (128,) or observed.dtype.kind not in 'ui'
            or observed.min() < 0 or observed.max() > 63):
        raise ValueError('Different classifiers or reference codes')
    prior = product(BITS[observed].mean(0, keepdims=True))
    unseen = ~np.isin(np.arange(64), observed)
    field = {}
    for key in ENGINES:
        p = predictions[key]
        if (p.ndim != 2 or p.shape[1] != 64 or not (p.min() >= 0 and p.max() <= 1)
                or np.max(np.abs(p.sum(1)-1)) > 1e-10
                or (key != 'joint_cytovi' and np.any(p[:, unseen]))):
            raise ValueError('Invalid joint probabilities or mass on unrepresented codes')
        field[key] = p
        field[key+'_smooth'] = .9*p + .1*prior
    return field


def additional(names, laws, extras, codes):
    """Compute only pairs that include at least one new method. Never mix the nominee."""
    if (laws.shape != (len(names), len(codes), 64) or len(names) < 2 or not extras
            or codes.ndim != 1 or codes.dtype.kind not in 'ui' or codes.min() < 0 or codes.max() >= 64
            or len(set(names) | set(extras)) != len(names)+len(extras)
            or any('+' in k for k in [*names, *extras])):
        raise ValueError('Invalid method or outcome table')
    n = len(names)-1
    rivals = [*names[:-1], *extras]
    observed = np.eye(64)[codes]
    old = (laws[:-1]-observed).reshape(n, -1)
    new = (np.stack(list(extras.values()))-observed).reshape(len(extras), -1)
    # Only the rectangular cross-products with the new residuals are needed.
    dot = np.c_[new @ old.T, new @ new.T] / len(codes)
    loss = np.r_[np.einsum('ij,ij->i', old, old)/len(codes), dot[:, n:].diagonal()]
    keys, values = list(extras), loss[n:].tolist()
    own = list(range(len(extras)))
    for i, j in combinations(range(len(rivals)), 2):
        if j < n:
            continue
        for tag, w in (('', .5), ('25:', .25), ('75:', .75)):
            if i >= n:
                own.append(len(keys))
            keys.append(tag + rivals[i] + '+' + rivals[j])
            values.append(w*w*loss[i] + (1.-w)**2*loss[j] + 2*w*(1.-w)*dot[j-n, i])
    return keys, np.array(values), own
