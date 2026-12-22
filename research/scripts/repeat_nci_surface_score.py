"""Paired absolute errors for each grid, retaining the original eight positions."""
from itertools import combinations

import numpy as np


def losses(bank, y):
    """The last method is evaluated against every other individual and three blends per pair."""
    if (y.ndim != 2 or y.shape[1] != 8 or not len(y) or not np.isfinite(y).all() or len(bank) < 2
            or any(not k or '+' in k or ':' in k or v.shape != y.shape or not np.isfinite(v).all()
                   for k,v in bank.items())):
        raise ValueError('Require a complete and uniquely named surface bank')
    rivals, candidate = list(bank)[:-1], next(reversed(bank))
    n = len(rivals)
    names = []
    errors = np.empty((n + 3*n*(n-1)//2 + 1, len(y), 8), dtype=float)

    def store(key, prediction):
        errors[len(names)] = np.abs(prediction-y)
        names.append(key)

    for k in rivals:
        store(k, bank[k])
    for prefix,w in (('',.5), ('25:',.25), ('75:',.75)):
        for a,b in combinations(rivals,2):
            store(prefix+a+'+'+b, w*bank[a] + (1.-w)*bank[b])
    store(candidate, bank[candidate])
    return names, errors.transpose(1,2,0)


def audit(bank, y, labels, errors):
    """Reconstruct mixtures by interpolating signed errors, checking every dose."""
    expected = len(bank)+3*(len(bank)-1)*(len(bank)-2)//2
    if (len(labels) != len(set(labels)) or len(labels) != expected or labels[-1] != next(reversed(bank))
            or set(bank)-set(labels) or errors.shape != (len(y),8,expected)):
        raise ValueError('Incomplete surface scores')
    residual = {k:y-p for k,p in bank.items()}
    keys = list(bank)
    for j,key in enumerate(labels):
        if '+' in key:
            tag, pair = key.split(':') if ':' in key else ('50',key)
            a,b = pair.split('+')
            if not (keys.index(a) < keys.index(b) < len(keys)-1 and tag in ('25','50','75')):
                raise ValueError('Unexpected blend')
            signed = residual[b]+(int(tag)/100)*(residual[a]-residual[b])
        else:
            signed = residual[key]
        if not np.allclose(abs(signed),errors[:,:,j],rtol=0.,atol=2.e-11):
            raise ValueError('Incorrect position losses')
