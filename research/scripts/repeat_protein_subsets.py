"""Exact sensitivity of a fixed forecast to the participant mix at each lab."""
import numpy as np


def _check(own, rivals):
    if (rivals.ndim != 2 or not rivals.size or own.shape != (len(rivals),)
            or not np.isfinite(own).all() or not np.isfinite(rivals).all()
            or own.min() <= 0 or rivals.min() <= 0):
        raise ValueError('Require positive matched participant losses')


def envelopes(own, rivals):
    """For each size k, select the most adverse k people separately per rival."""
    _check(own, rivals)
    sorted_gap = np.sort(rivals - own[:, None], axis=0)
    cumulative = np.cumsum(sorted_gap, axis=0)
    best = np.argmin(cumulative, axis=1)
    sizes = np.arange(1, len(own)+1)
    return cumulative[sizes-1, best] / sizes, best


def worst_relative(own, rivals, k):
    """Find the smallest competitor/nominee ratio by fractional programming.

    At the optimal ratio, the minimum sum of competitor minus ratio times
    nominee over subsets is exactly zero. A feasible subset with zero sum
    and a nonnegative minimum over all alternatives certify the result.
    """
    _check(own, rivals)
    if not 1 <= k <= len(own):
        raise ValueError('Bad subset size')
    ratio = rivals.sum(0).min() / own.sum()
    for _ in range(100):
        diff = rivals - ratio * own[:, None]
        minimum = np.partition(diff, k-1, axis=0)[:k].sum(0)
        method = int(minimum.argmin())
        ids = np.argsort(diff[:, method], kind='stable')[:k]
        current = rivals[ids, method].sum() / own[ids].sum()
        if abs(current-ratio) <= 1e-14 * max(1., abs(current)):
            # Use a full sort and a direct rescore to check the selected rows.
            check = np.sort(rivals-current*own[:, None], axis=0)[:k].sum(0).min()
            achieved = rivals[ids].mean(0).min() / own[ids].mean()
            certificate = max(abs(check)/(k*own.min()), abs(achieved-current))
            if not certificate < 1e-11:
                raise ArithmeticError('Uncertified subset optimum')
            return 100 * (1.-1./current), method, ids, float(certificate)
        ratio = current
    raise ArithmeticError('Subset optimization did not converge')
