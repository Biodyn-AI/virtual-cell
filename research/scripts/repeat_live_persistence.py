"""Add older visible features to the two-hour division risk estimators."""
import numpy as np
from scipy.special import expit, logit


def joined(train, test, history):
    """Keep archived standardized columns and scale older states on pilot rows only."""
    if (train.ndim != 2 or test.ndim != 2 or train.shape[1] != test.shape[1] or not len(train)
            or history.shape != (len(train)+len(test),24) or not np.isfinite(history).all()):
        raise ValueError('Require 24 history features aligned to pilot then query')
    pilot = history[:len(train)]
    mean = pilot.mean(0,dtype=np.float64).astype(np.float32)
    scale = pilot.std(0,dtype=np.float64).clip(1.e-6).astype(np.float32)
    z = ((history-mean)/scale).clip(-5.,5.)
    return np.column_stack((train,z[:len(train)])), np.column_stack((test,z[len(train):]))


def log_pool(a, b):
    """Give each classifier equal weight in the log odds of a witnessed split."""
    if (not len(a) or a.shape != b.shape or a.ndim != 1
            or any(not (0 <= p.min() and p.max() <= 1) for p in (a,b))):
        raise ValueError('Require two aligned probability vectors')
    return expit(.5*(logit(a.clip(1e-6,1-1e-6))+logit(b.clip(1e-6,1-1e-6))))
