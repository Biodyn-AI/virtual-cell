"""Audit published five-marker losses from participant error products alone."""
import csv
import gzip
from itertools import combinations

import numpy as np

from scripts.repeat_sparse_keys import TARGETS


def _losses(labels, mean):
    # For squared error, the loss of a mixture is the mixture of the losses
    # minus the variance between its members. Use linear packed offsets here
    # so that an error in the original matrix unpacker cannot cancel out.
    n = len(labels)
    if len(set(labels)) != n or mean.shape != (6, n * (n + 1) // 2):
        raise ValueError('Packed width or roster mismatch')
    start = np.cumsum([0, *range(n, 1, -1)])
    single = mean[:, start].T
    yield labels, single
    if n == 1:
        return
    left, right = np.triu_indices(n, k=1)
    cross = mean[:, start[left] + right - left].T
    between = single[left] + single[right] - 2 * cross
    if np.min(between) < -1e-11:
        raise ValueError('Negative squared distance')
    for pct in (25, 50, 75):
        weight = pct / 100
        values = weight * single[left] + (1 - weight) * single[right]
        values -= weight * (1 - weight) * between
        yield (f'{pct}%:{a}+{b}' for a, b in combinations(labels, 2)), values


def audit_points(path, labels, mean):
    """Stream all point rows including the sensitivity mixing in the nominee."""
    gap = 0.
    count = 0
    with gzip.open(path, 'rt', newline='') as stream:
        read = csv.reader(stream)
        if next(read, None) != ['forecast', 'all', *TARGETS]:
            raise ValueError('Unexpected point columns')
        for names, values in _losses(labels, mean):
            expected = np.column_stack((values.mean(1), values))
            saved = np.empty_like(expected)
            for i, key in enumerate(names):
                row = next(read, [])
                if len(row) != 8 or row[0] != key:
                    raise ValueError(f'Unexpected point row at {count+i}')
                saved[i] = row[1:]
            delta = np.max(np.abs(saved - expected))
            if not delta < 1e-11 or np.min(saved) < 0:
                raise ValueError(f'Loss disagreement of {delta}')
            gap = max(gap, float(delta))
            count += len(values)
        if next(read, None) is not None:
            raise ValueError('Unexpected trailing rows')
    return dict(points=count, gap=gap)


def check_field(labels, scores, nominee, summary):
    """Verify best value, winner eligibility, gap and rank allowing roundoff ties."""
    tol = 1e-11
    best = scores.min()
    lo = 1 + np.sum(scores < nominee - tol)
    hi = 1 + np.sum(scores <= nominee + tol)
    if (len(labels) != len(scores) or len(labels) != summary['competitors']
            or not lo <= summary['rank'] <= hi
            or abs(scores[labels.index(summary['winner'])] - best) > tol):
        raise ValueError('Wrong competitor, roster or rank')
    actual = [summary[k] for k in ('loss', 'rival_loss', 'gain', 'percent')]
    expected = [nominee, best, best - nominee, 100 * (best - nominee) / best]
    if not np.allclose(actual, expected, atol=tol, rtol=0.):
        raise ValueError('Point estimate mismatch')


def audit_fields(labels, groups, mean, assignment, comparisons):
    """Independently check the full roster, each control and marker subgroup."""
    if groups['full'] != list(range(len(labels) - 1)):
        raise ValueError('Incorrect primary field')
    single = next(_losses(labels, mean))[1].mean(1)
    seen = set()

    def compare(key, names, risk, estimate):
        check_field(names, risk, estimate, comparisons[key])
        seen.add(key)
        if (key == 'full' or key in {k + '_full' for k in TARGETS}) and comparisons[key]['gain'] > 0:
            repeat = key + '_65536'
            check_field(names, risk, estimate, comparisons[repeat])
            if comparisons[repeat]['draws'] != 65536:
                raise ValueError('Missing high resolution check')
            seen.add(repeat)

    for i, key in enumerate(labels[:-1]):
        compare(key, [key], single[i:i + 1], single[-1])
    compare('individuals', labels[:-1], single[:-1], single[-1])
    compare('assignment', ['random'], np.array([assignment]), single[-1])
    n = len(labels)
    left, right = np.triu_indices(n)
    for key, ids in {**groups, 'with_nominee': list(range(n))}.items():
        if not ids or ids != sorted(set(ids)):
            raise ValueError('Expected ordered subgroup')
        selected = np.zeros(n, bool)
        selected[ids] = True
        parts = []
        names = []
        for methods, values in _losses([labels[i] for i in ids], mean[:, selected[left] & selected[right]]):
            names.extend(methods)
            parts.append(values)
        risk = np.concatenate(parts)
        if key == 'with_nominee':
            names.pop(n - 1)
            risk = np.delete(risk, n - 1, axis=0)
        compare(key, names, risk.mean(1), single[-1])
        if key in ('full', 'standard_plus_public'):
            for j, marker in enumerate(TARGETS):
                compare(marker + '_' + key, names, risk[:, j], mean[j, -1])
    if set(comparisons) != seen:
        raise ValueError('Unexpected endpoints')
    return len(seen)
