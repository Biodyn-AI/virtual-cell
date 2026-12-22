"""Bounds on the error attainable with fixed mixtures of count forecasts."""
import numpy as np
from scripts.repeat_five_integrated import mixtures
from scripts.repeat_five_simplex import simplex


def costs(matrix, weights):
    """Average of the original marker losses, with no numerical penalty."""
    return float(np.einsum('mi,mij,mj->', weights, matrix, weights) / len(matrix))


def optimum(left, right=None, by_marker=False):
    """Certify the minimum of the larger of two laboratory loss ratios.

    Candidate weights minimize a weighted quadratic. The value at those
    weights bounds the minimax error from above. Its affine tangent minimized
    over the simplex bounds the weighted quadratic and thus minimax from below.
    Only candidate generation uses a small diagonal for duplicate forecasts.
    """
    if right is None:
        right = left
    if (left.ndim != 3 or left.shape != right.shape or not left.size
            or left.shape[1] != left.shape[2]):
        raise ValueError('Require matching marker error products')
    floor = 0.
    for matrix in (left, right):
        if not np.isfinite(matrix).all() or abs(matrix - matrix.swapaxes(1, 2)).max() > 1e-12:
            raise ValueError('Require finite symmetric products')
        floor = min(floor, float(np.linalg.eigvalsh(matrix).min()))
    if floor < -1e-10:
        raise ValueError('Indefinite loss matrix')
    # A simplex has squared diameter two. Allow for small negative eigenvalues
    # from numerical roundoff in the tangent lower bound.
    ridge = np.eye(left.shape[1]) * 1e-10
    start, stop = 0., 1.
    for _ in range(60):
        alpha = (start + stop) / 2
        joint = alpha*left + (1.-alpha)*right
        if by_marker:
            w = np.stack([simplex(m + ridge)[0] for m in joint])
        else:
            w = np.tile(simplex(joint.mean(0) + ridge)[0], (len(left), 1))
        a, b = costs(left, w), costs(right, w)
        gradient = 2*np.einsum('mij,mj->mi', joint, w)
        linear = gradient.min(1).mean() if by_marker else gradient.mean(0).min()
        lower = float(linear - costs(joint, w) + 2*floor - 1e-12)
        upper = max(a, b)
        if lower > upper:
            raise ArithmeticError('Inverted bounds')
        if upper - lower < 1e-8:
            return w, lower, upper, alpha
        if a > b:
            start = alpha
        else:
            stop = alpha
    raise ArithmeticError('Did not certify the minimax value')


def omit(total, n, row):
    return total/n if row is None else (total-row)/(n-1)


def compare(matrix, indices, weights):
    """Reconstruct the original field from historical products and held weights."""
    direct = matrix[:, indices, :][:, :, indices]
    # The last fit is the nominee. Include every other fit in the primary field.
    rivals = weights[:-1].transpose(1, 0, 2)
    cross = (rivals @ matrix[:, indices, :]).mean(0)
    corner = (rivals @ direct @ rivals.swapaxes(1, 2)).mean(0)
    all_rivals = np.block([[matrix.mean(0), cross.T], [cross, corner]])
    scores = mixtures(all_rivals, list(range(len(all_rivals))))
    held = costs(direct, weights[-1])
    return direct, float(scores.min()), held, 1 + int((scores < held).sum())
