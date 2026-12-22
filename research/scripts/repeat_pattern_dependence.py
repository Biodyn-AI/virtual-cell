"""Transfer a participant's reference associations while fixing query bit probabilities."""
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.repeat_pattern_target import BITS, normalize, product


PRIOR = 64.
MAX_SWEEPS = 512
TOLERANCE = 1e-9


def log_association(codes):
    """Log ratio of the smoothed reference table to its own independent product."""
    codes = np.asarray(codes)
    if codes.shape != (128,) or codes.dtype.kind not in 'ui' or codes.min() < 0 or codes.max() >= 64:
        raise ValueError('Require 128 integer reference codes in [0, 63]')
    counts = np.bincount(codes.astype(int), minlength=64)
    rates = counts @ BITS / len(codes)
    expected = product(rates[None, :])[0]
    # A constant reference bit supplies no association evidence. Copy the
    # observed stratum's ratios into the missing stratum, omitting that bit.
    fixed = (rates == 0) | (rates == 1)
    index = np.where(fixed, rates, BITS).astype(int) @ (1 << np.arange(6))
    return np.log((counts[index] / expected[index] + PRIOR) / (len(codes) + PRIOR))


@threadpool_limits.wrap(limits=1)
def predict(independent, codes):
    """Iterative proportional fitting of six bit margins, independently for each row."""
    independent = normalize(independent)
    ones = independent @ BITS
    # Compute both tails directly so exact zero-probability states stay impossible.
    p = ones / (ones + independent @ (1-BITS))
    # Leave only unresolved queries at their independent fallback.
    output = product(p)
    targets = np.stack((1-p, p), axis=2)
    joint = normalize(output * np.exp(log_association(codes)))
    active = np.arange(len(joint))
    for _ in range(MAX_SWEEPS):
        for j in range(6):
            # Bit j alternates in runs of length 2**j in the registered code order.
            groups = joint.reshape(len(joint), -1, 2, 1 << j)
            totals = groups.sum(axis=(1, 3))
            scale = np.divide(targets[active, j], totals, out=np.zeros_like(totals), where=totals > 0)
            groups *= scale[:, None, :, None]
        # Stop rows independently so a hard query cannot affect any other fit.
        converged = (np.abs(joint @ BITS - p[active]) <= TOLERANCE).all(1)
        if converged.any():
            output[active[converged]] = joint[converged]
            if converged.all():
                break
            active, joint = active[~converged], joint[~converged]
    return output
