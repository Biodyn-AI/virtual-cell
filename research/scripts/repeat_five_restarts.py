"""Average over reference draws and apply previously validated duration weights."""
import numpy as np
import torch

from scripts.repeat_five_horizon import folds,minimum

DIRECT=('restarts_once','restarts_fixed','restarts_long','restarts_personal',
        'restarts_shared','restarts_prior','restarts_product','restarts_all')


def seeds(repeat):
    """Reuse the original two streams exactly once."""
    if repeat not in range(4):
        raise ValueError('Expected one of four restarts')
    base=47000 if repeat==0 else 49400+10*repeat
    return base+1,base+2


def duration(n,proof):
    """Reconstruct the validation loss using the size of each held group."""
    gram=np.zeros((2,6,6))
    for (train,val),fold in zip(folds(n),proof['validation'],strict=True):
        if train.tolist()!=fold['train'] or val.tolist()!=fold['held']:
            raise ValueError('Incorrect participant split')
        scores=np.asarray(fold['scores'])
        if scores.shape!=(16,2,6,6) or not np.isfinite(scores).all():
            raise ValueError('Invalid validation losses')
        gram+=scores.mean(0)*len(val)/n
    w=np.asarray(proof['weights'][-1])
    if (not np.allclose(gram,proof['gram'],rtol=0.,atol=2.e-15)
            or w.shape!=(6,) or not np.allclose(minimum(gram[0])[0],w,rtol=0.,atol=1.e-12)):
        raise ValueError('Invalid duration weights')
    return w


def normalize(logits):
    """Combine the two original or all eight logit matrices, then normalize."""
    if (logits.ndim!=3 or logits.shape[0] not in (2,8) or logits.shape[2]!=64
            or not torch.isfinite(logits).all()):
        raise ValueError('Expected two or eight finite estimates for each of 64 states')
    return logits.mean(0).softmax(-1).numpy()
