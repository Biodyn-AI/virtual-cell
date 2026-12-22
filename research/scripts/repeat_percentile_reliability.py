"""Learn which antibody estimates are reliable from paired reference cells."""
import numpy as np


def measurements(counts, held):
    """Describe each participant and the mean of their peers, excluding self."""
    n = len(counts)
    if (n < 2 or counts.shape != (n, 128, 6) or counts.dtype.kind not in 'ui' or counts.min() < 0
            or held.shape != (n, 4, 128, 6) or not (held.min() >= 0 and held.max() <= 1)):
        raise ValueError('Need 128 paired examples for each of two or more people')
    ties = np.empty((n, 6))
    for i, person in enumerate(counts):
        for j, channel in enumerate(person.T):
            frequency = np.unique(channel, return_counts=True)[1]
            ties[i, j] = frequency @ (frequency-1)/(128*127)
    # Each held rank compares a cell with itself and 31 other cells.
    mean = .5*(held[:, 0]+held[:, 2])
    a = (mean-.5)*(32/31)
    d = (held[:, 2]-held[:, 0])*(32/31)
    r = (held[:, 3]-mean)*(32/31)
    own = np.stack([(counts == 0).mean(1)-.25, ties-.25, 25*(a*a).mean(1)-.5,
                    50*(a*r).mean(1), 250*(d*d).mean(1), 250*(d*r).mean(1)], axis=2)
    own = own.clip(-2., 2.)
    peers = (own.sum(0)-own)/(n-1)
    return np.concatenate([own, peers], axis=2)


def interactions(experts, signals):
    """Modulate the common prediction and disagreements, keeping each rank mean fixed."""
    if (experts.ndim != 3 or experts.shape[0] != 12 or experts.shape[2] != 6
            or signals.shape != (6, 12) or not np.isfinite(signals).all()
            or not (experts.min() >= 0 and experts.max() <= 1)):
        raise ValueError('Expect twelve experts and twelve cues for six markers')
    directions = experts.astype(float)
    directions[1:] -= directions[:1]
    directions[0] = experts.mean(0)-.5
    directions -= directions.mean(1, keepdims=True)
    return (directions.transpose(1,2,0)[:, :, None, :] * signals[:, :, None]).reshape(-1, 6, 144)
