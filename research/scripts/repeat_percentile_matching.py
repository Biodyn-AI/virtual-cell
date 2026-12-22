"""Use measurement distributions to identify informative reference participants."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from scripts.repeat_percentile_feedback import blocks


def weights(descriptors):
    """Exclude self, sharing the fractional last place among equally close peers."""
    n = len(descriptors)
    if n < 2 or descriptors.ndim != 2 or not np.isfinite(descriptors).all():
        raise ValueError('Require finite profiles for at least two people')
    distance = cdist(descriptors, descriptors, 'sqeuclidean') / descriptors.shape[1]
    np.fill_diagonal(distance, np.inf)
    mass = (n-1)/4
    last = np.sort(distance, axis=1)[:, [int(np.ceil(mass))-1]]
    closer, tied = distance < last, distance == last
    fraction = (mass - closer.sum(1)) / tied.sum(1)
    return softmax(-distance, axis=1), (closer + fraction[:, None]*tied) / mass


def pooled(x, y, kernels):
    """Combine the ridge sufficient statistics, keeping the penalty per person."""
    xt = x.transpose(0, 2, 1)
    gram = np.tensordot(kernels, xt @ x, axes=1)
    rhs = np.tensordot(kernels, xt @ y, axes=1)
    return np.linalg.solve(gram + 32.*np.eye(x.shape[2]), rhs)


def _profiles(rows):
    quantiles = np.quantile(np.log1p(rows.astype(float)), [.1, .5, .9], axis=0)
    return np.r_[quantiles, (rows == 0).mean(0)[None]].ravel()


def matching(counts, measured, held, queries):
    """Supply 36 deviations from uniform pooling for both true and permuted profiles."""
    n = len(counts)
    if (counts.shape != (n, 128, 6) or measured.shape != counts.shape
            or held.shape != (n, 4, 128, 6) or len(queries) != n):
        raise ValueError('Require aligned reference banks, four rotations and query packets')
    visible = np.stack([_profiles(np.vstack([x,q[0]])) for x,q in zip(counts,queries,strict=True)])
    hidden = np.stack([_profiles(y) for y in measured])
    profile = np.column_stack((visible, hidden))
    profile = (profile-profile.mean(0)) / np.maximum(profile.std(0), .1)
    shuffle = np.random.default_rng(33401).permutation(n)
    kernels = [(1.-np.eye(n))/(n-1)]
    for p in (profile, profile[shuffle]):
        for group in (p[:, :24], p[:, 24:], p):
            kernels.extend(weights(group))

    # Each held rank uses a 32-cell comparison group, including one self-tie.
    errors = (held[:, 3]-.5*(held[:, 0]+held[:, 2]))*(32/31)
    refs = []
    for x,(control,_,matched,_) in zip(counts,held,strict=True):
        rotations = [blocks(x[s],control[s],matched[s]) for s in np.split(np.arange(128),4)]
        refs.append([np.vstack(group) for group in zip(*rotations,strict=True)])
    features = [blocks(*q) for q in queries]
    active, shuffled = [[] for _ in queries], [[] for _ in queries]
    for j,group in enumerate(zip(*refs,strict=True)):
        fits = pooled(np.stack(group), errors, np.stack(kernels))
        changes = fits[1:]-fits[0]
        for i,parts in enumerate(features):
            z = parts[j] * ((len(parts[j])-1)/len(parts[j]))
            values = (z @ changes[:, i]).transpose(1,2,0)
            active[i].append(values[:, :, :6])
            shuffled[i].append(values[:, :, 6:])
    return [np.dstack(p) for p in active], [np.dstack(p) for p in shuffled]
