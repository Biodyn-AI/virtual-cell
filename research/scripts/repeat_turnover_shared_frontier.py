"""Certify a common mixture's best attainable relative error across two historical labs."""

import io
import json
import sys

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def common_bound(predictions, targets, benchmarks, names):
    matrices = []
    responses = []
    sizes = [len(y) for y in targets]
    for matrix, outcome, baseline in zip(predictions, targets, benchmarks, strict=True):
        if (baseline <= 0 or matrix.shape != (len(outcome), len(names)) or len(outcome) == 0
                or not np.isfinite(matrix).all() or not np.isfinite(outcome).all()):
            raise ValueError('Each receiver needs finite predictions, outcomes and a positive reference error')
        matrices.append(matrix / baseline)
        responses.append(outcome / baseline)
    if len(matrices) != 2 or len(set(names)) != len(names):
        raise ValueError('The comparison requires two independent sites and aligned, unique methods')

    prediction = np.vstack(matrices)
    outcome = np.concatenate(responses)
    n = len(outcome)
    site_mean = sparse.block_diag([np.full((1, count), 1/count) for count in sizes], format='csr')
    identity = sparse.eye(n, format='csr')
    cost = np.zeros(2 * n + 2)
    cost[:2*n] = np.r_[outcome, -outcome]
    cost[2*n:] = 1.
    # Start with each site's best single method. The pricing step checks every omitted
    # predictor against the dual certificate, so no heuristic active-set cutoff is needed.
    active = sorted({int(np.abs(p - y[:, None]).mean(0).argmin()) for p, y in zip(matrices, responses, strict=True)})
    for iteration in range(1, len(names) + 1):
        count = len(active)
        design = sparse.csr_matrix(prediction[:, active])
        bounds = sparse.bmat([
            [design, -identity, sparse.csr_matrix((n, 1))],
            [-design, -identity, sparse.csr_matrix((n, 1))],
            [sparse.csr_matrix((2, count)), site_mean, -np.ones((2, 1))],
        ], format='csr')
        solution = linprog(
            np.r_[np.zeros(count+n), 1.], A_ub=bounds, b_ub=cost,
            A_eq=sparse.csr_matrix(np.r_[np.ones(count), np.zeros(n + 1)][None, :]), b_eq=[1.],
            bounds=[(0., None)]*(count+n) + [(None, None)], method='highs',
            options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9},
        )
        if not solution.success:
            raise ValueError(solution.message)
        weights = np.maximum(0., solution.x[:count])
        weights /= weights.sum()
        errors = [float(np.abs(p[:, active] @ weights-y).mean()) for p, y in zip(predictions, targets, strict=True)]
        upper = max(e/b-1 for e, b in zip(errors, benchmarks, strict=True))
        lagrange = np.maximum(0., -solution.ineqlin.marginals[-2:])
        lagrange /= lagrange.sum()
        limits = np.concatenate([np.full(k, weight/k) for k, weight in zip(sizes, lagrange, strict=True)])
        dual = np.clip(-solution.ineqlin.marginals[:n] + solution.ineqlin.marginals[n:2*n], -limits, limits)
        # A feasible dual supplies a rigorous lower bound over *all* columns, even
        # when only a few of those columns were present in the optimization step.
        prices = dual @ prediction
        lower = float(prices.min() - dual @ outcome - lagrange.sum())
        gap = upper-lower
        if -1e-9 <= gap <= 1e-7:
            return dict(relative_minimum_worst_excess=upper, certified_lower_bound=lower,
                        primal_dual_gap=max(0., gap), site_errors=errors, benchmarks=list(benchmarks),
                        active_columns=count, iterations=iteration, candidates=len(names),
                        weights={names[i]: float(w) for i, w in zip(active, weights, strict=True) if w > 1e-9})
        entering = int(np.argmin(prices))
        if entering in active:
            raise ValueError(f'The minimax bound could not be certified, primal-dual gap {gap}')
        active.append(entering)
    raise ValueError('All columns were exhausted before certification')


if __name__ == '__main__':
    with np.load(io.BytesIO(sys.stdin.buffer.read())) as packet:
        report = common_bound([packet['x0'], packet['x1']], [packet['y0'], packet['y1']],
                              packet['benchmarks'].tolist(), packet['names'].tolist())
    print(json.dumps(report, allow_nan=False))
