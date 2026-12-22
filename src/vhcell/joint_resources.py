"""Joint event feasibility on a single, explicitly supplied metabolic operator."""

import numpy as np

from vhcell.biosynthesis import _primal_quality, _quality_passes


def prepare_joint_certificate(endpoints, matrix, bounds):
    """Validate pure endpoints and one common zero-event baseline once.

    Endpoint solves can use narrower temporary bounds to select pure events.
    Every lifted endpoint must also satisfy the supplied COMMON operator and
    final bounds. Other event coordinates must be literal zeros, avoiding
    hidden event offsets when requests are far below LP tolerances.
    """
    if not endpoints:
        raise ValueError('At least one pure endpoint is required')
    matrix = matrix.tocsr(copy=True)
    bounds = np.asarray(bounds, dtype=float).copy()
    ids = list(endpoints[0]['_reaction_ids'])
    if (matrix.shape[1] != len(ids) or bounds.shape != (len(ids), 2)
            or len(set(ids)) != len(ids) or not np.all(np.isfinite(matrix.data))
            or not np.all(np.isfinite(bounds)) or np.any(bounds[:, 0] > bounds[:, 1])):
        raise ValueError('One finite common operator, reaction order and bounds are required')
    tasks = np.asarray([ids.index(endpoint['translation_reaction']) for endpoint in endpoints])
    ports = np.asarray([ids.index(endpoint['delivery_reaction']) for endpoint in endpoints])
    if len(set([*tasks, *ports])) != 2 * len(endpoints):
        raise ValueError('Every event needs its own task and accounting drain')
    capacities, peaks = [], []
    for index, endpoint in enumerate(endpoints):
        capacity = endpoint['capacity']
        if (capacity is None or not np.isfinite(capacity) or capacity < 0
                or endpoint['certificate_status'] != 'numerical_endpoint_certificate'
                or endpoint['_reaction_ids'] != ids
                or endpoint['_stoichiometry'].shape != matrix.shape
                or (endpoint['_stoichiometry'] != matrix).nnz):
            raise ValueError('Pure endpoints must share the same certified operator and order')
        zero, peak = [np.asarray(endpoint[key], dtype=float) for key in ['_zero_fluxes', '_capacity_fluxes']]
        if (zero.shape != (len(ids),) or peak.shape != zero.shape
                or not np.all(np.isfinite(zero)) or not np.all(np.isfinite(peak))
                or not _quality_passes(_primal_quality(matrix, bounds, zero))
                or not _quality_passes(_primal_quality(matrix, bounds, peak))
                or np.any(zero[[*tasks, *ports]] != 0)):
            raise ValueError('A common endpoint is infeasible or its baseline contains a birth')
        for other in range(len(endpoints)):
            expected = capacity if other == index else 0
            values = peak[[tasks[other], ports[other]]]
            if (((other != index or capacity == 0) and np.any(values != 0))
                    or (other == index and np.any(abs(values - expected) > 1e-10 * max(capacity, 1e-15)))):
                raise ValueError('A pure endpoint contains a different or mismatched event')
        capacities.append(capacity)
        peaks.append(peak.copy())
    baseline = np.asarray(endpoints[0]['_zero_fluxes'], dtype=float).copy()
    return {'_matrix': matrix, '_bounds': bounds, '_reaction_ids': ids,
            '_baseline': baseline, '_increments': np.asarray(peaks) - baseline,
            '_capacities': np.asarray(capacities), '_tasks': tasks, '_ports': ports,
            'scope': 'Common-polytope inner feasibility certificate, not an optimal allocation or kinetic resource feedback.'}


def joint_flux_witness(certificate, requested, *, include_fluxes=True):
    """Admit simultaneous events only if their combined convex weights fit.

    All rates are mmol of the specified event/gDW/h. A transcript and a protein
    have separate owners and stoichiometries; alternative references partition
    their respective rate rather than duplicating it.
    """
    requested = np.asarray(requested, dtype=float)
    capacities = certificate['_capacities']
    if requested.shape != capacities.shape or not np.all(np.isfinite(requested)) or np.any(requested < 0):
        raise ValueError('One finite nonnegative request per event is required')
    if np.any(certificate['_baseline'][[*certificate['_tasks'], *certificate['_ports']]] != 0):
        return {'admitted': False, 'reason': 'common_baseline_contains_birth_offset'}
    if np.any((capacities == 0) & (requested > 0)):
        return {'admitted': False, 'reason': 'positive_request_has_zero_capacity'}
    weights = np.divide(requested, capacities, out=np.zeros_like(requested), where=capacities > 0)
    if weights.sum() > 1:
        return {'admitted': False, 'reason': 'outside_joint_inner_certificate', 'sum_endpoint_weights': float(weights.sum())}
    parts = weights[:, None] * certificate['_increments']
    fluxes = certificate['_baseline'] + parts.sum(axis=0)
    quality = _primal_quality(certificate['_matrix'], certificate['_bounds'], fluxes)
    incremental = np.asarray([float(np.max(abs(certificate['_matrix'] @ part))) / rate if rate else 0
                              for part, rate in zip(parts, requested)])
    tasks, ports = fluxes[certificate['_tasks']], fluxes[certificate['_ports']]
    tolerance = 1e-10 * requested
    if (not np.all(np.isfinite(fluxes)) or not _quality_passes(quality)
            or not np.all(np.isfinite(incremental)) or np.any(incremental > 1e-6)
            or np.any(tasks[requested == 0] != 0) or np.any(ports[requested == 0] != 0)
            or np.any(abs(tasks - requested) > tolerance) or np.any(abs(ports - requested) > tolerance)):
        return {'admitted': False, 'reason': 'joint_witness_quality_rejected',
                'incremental_balance_per_event': incremental.tolist(), **quality}
    report = {'admitted': True, 'requested': requested.tolist(), 'endpoint_weights': weights.tolist(),
              'sum_endpoint_weights': float(weights.sum()), 'task_fluxes': tasks.tolist(),
              'delivery_fluxes': ports.tolist(), 'incremental_balance_per_event': incremental.tolist(), **quality}
    if include_fluxes:
        report['fluxes'] = fluxes
    return report
