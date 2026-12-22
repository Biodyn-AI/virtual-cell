#!/usr/bin/env python3
"""Registered source-equation analysis; legacy MATLAB curves remain quarantined."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import platform

for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[name] = '1'

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from vhcell.ferroptosis_scalar import (
    ROSParameters, erastin_stimulus, integrate_scalar, nonnegative_steady_states,
    reaction_derivative, reaction_rate, source_branches, source_stimulus_grid,
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_difference(left, right, absolute, relative):
    return float(np.max(abs(left-right)/(absolute+relative*np.maximum(abs(left), abs(right)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--protocol-sha', required=True)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT or digest(args.protocol) != args.protocol_sha:
        raise ValueError('Exact project root and reviewed protocol required')
    protocol = json.loads(args.protocol.read_text())
    def authenticate():
        if digest(args.protocol) != args.protocol_sha or any(digest(ROOT/name) != checksum for name, checksum in protocol['input_sha256'].items()):
            raise ValueError('A registered source, executable or test changed')
    authenticate()
    if hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    budget = protocol['maximum_output_bytes']
    def disk_guard(extra):
        project = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
        if project+extra+protocol['reserved_other_outputs_bytes'] >= 1024**3 or shutil.disk_usage(ROOT).free-extra <= 1024**3:
            raise RuntimeError('Project/reserved-output/free-disk budget failed')
    disk_guard(budget)
    output = ROOT/protocol['output_directory']
    output.mkdir(parents=True, exist_ok=False)
    (output/'manifest.json').write_text(json.dumps({'protocol_sha256':args.protocol_sha,
        'protocol':protocol}, indent=2)+'\n')
    started = time.monotonic()
    phase = 'source_grid'
    try:
        stimulus = source_stimulus_grid()
        exponents = protocol['positive_feedback_exponents']
        if len(stimulus) != protocol['stimulus_count'] or exponents != [3, 2, 1]:
            raise ValueError('Registered source grid changed')
        shape = (len(exponents), len(stimulus))
        predictions = {key:np.full(shape, np.nan) for key in ['LSS', 'USS', 'HSS']}
        root_count = np.zeros(shape, dtype=np.int8)
        largest_residual, minimum_slope = 0., float('inf')
        sweeps = []
        for row, exponent in enumerate(exponents):
            for column, strength in enumerate(stimulus):
                phase = 'source_grid_n'+str(exponent)+'_index'+str(column)
                parameters = ROSParameters(n_positive=exponent, stimulus=float(strength))
                roots = nonnegative_steady_states(parameters)
                branches = source_branches(roots)
                for key in predictions:
                    predictions[key][row, column] = branches[key]
                root_count[row, column] = len(roots)
                slopes = reaction_derivative(roots, parameters)
                if len(roots) not in [1, 3] or not np.array_equal(np.sign(slopes), [-1] if len(roots) == 1 else [-1, 1, -1]):
                    raise ValueError('Simple-root phase-line stability failed')
                residual = np.max(abs(reaction_rate(roots, parameters))/(1+parameters.basal+parameters.positive+(parameters.decay+parameters.negative)*roots))
                largest_residual = max(largest_residual, float(residual))
                minimum_slope = min(minimum_slope, float(np.min(abs(slopes))))
                if time.monotonic()-started > protocol['internal_time_limit_seconds']:
                    raise RuntimeError('Bounded scalar evaluation time exhausted')
            selected = stimulus[root_count[row] == 3]
            sweeps.append({'n_positive':exponent, 'one_root_points':int(np.sum(root_count[row] == 1)),
                'three_root_points':len(selected),
                'three_root_sampled_stimulus_range':None if not len(selected) else [float(selected[0]), float(selected[-1])]})
        np.savez_compressed(output/'source_grid.npz', stimulus=stimulus,
            n_positive=np.asarray(exponents), root_count=root_count, **predictions)

        phase = 'independent_analytic_ODE_control'
        times = np.linspace(0., protocol['ODE_duration_source_units'], protocol['ODE_points'])
        linear = ROSParameters(basal=.4, decay=.2, positive=0., negative=0.)
        exact = 2.+(.7-2.)*np.exp(-.2*times)
        analytic = {}
        for method in ['RK45', 'BDF']:
            trajectory = integrate_scalar(linear, .7, times, method=method, rtol=1e-9)
            error = normalized_difference(trajectory, exact, 1e-8, 1e-6)
            if error > 1:
                raise ValueError('Independent analytic ODE control failed')
            analytic[method] = error

        phase = 'source_scalar_ODE_convergence'
        traces, ODE_checks = {}, []
        for dose in protocol['ODE_erastin_doses_source_uM']:
            parameters = ROSParameters(stimulus=float(erastin_stimulus(dose)))
            roots = nonnegative_steady_states(parameters)
            upper = (parameters.basal+parameters.positive)/parameters.decay
            for label, initial, target in [('lower', float(roots[0]/2), float(roots[0])),
                                           ('upper', upper, float(roots[-1]))]:
                name = str(dose)+'_'+label
                phase = 'source_scalar_ODE_'+name
                standard = integrate_scalar(parameters, initial, times, rtol=1e-7)
                tight = integrate_scalar(parameters, initial, times, rtol=1e-9)
                independent = integrate_scalar(parameters, initial, times, method='BDF', rtol=1e-9)
                convergence = normalized_difference(standard, tight, 1e-8, 1e-5)
                cross_method = normalized_difference(independent, tight, 1e-8, 1e-5)
                terminal = abs(float(tight[-1])-target)/(1e-6+1e-5*abs(target))
                if max(convergence, cross_method, terminal) > 1:
                    raise ValueError('Scalar convergence/phase-line terminal limit failed')
                traces[name+'_RK45'] = standard
                traces[name+'_RK45_tight'] = tight
                traces[name+'_BDF'] = independent
                ODE_checks.append({'dose_source_uM':dose, 'initial_region':label, 'initial_AU':initial,
                    'target_equilibrium_AU':target, 'standard_tight_normalized_error':convergence,
                    'cross_method_normalized_error':cross_method, 'terminal_normalized_error':terminal})
        np.savez_compressed(output/'scalar_ODE_checks.npz', times_source_units=times, **traces)
        authenticate()
        result = {'created_utc':datetime.now(timezone.utc).isoformat(), 'passed_source_equation_checks':True,
            'protocol_sha256':args.protocol_sha, 'sweeps':sweeps, 'source_default_parameters':asdict(ROSParameters()),
            'runtime':{'python':platform.python_version(), 'numpy':np.__version__, 'scipy':scipy.__version__},
            'maximum_scaled_original_RHS_root_residual':largest_residual,
            'minimum_absolute_root_slope':minimum_slope, 'analytic_ODE_normalized_errors':analytic,
            'ODE_checks':ODE_checks, 'legacy_fixture_numeric_values_read':False,
            'native_MATLAB_curve_reproduction_claim':False, 'experimental_validation':False,
            'spatial_wave_or_death_model_executed':False, 'MCF10A_parameter_transfer':False,
            'wall_seconds':time.monotonic()-started,
            'scope':'Current-source scalar normalized ROS equation port and numerical checks only; no legacy-curve identity, spatial death or physiological time calibration claim.'}
        result['artifact_sha256'] = {p.name:digest(p) for p in output.iterdir() if p.is_file()}
        payload = json.dumps(result, indent=2, allow_nan=False)+'\n'
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())+len(payload.encode()) > budget:
            raise RuntimeError('Scalar artifact budget exceeded')
        disk_guard(len(payload.encode()))
        (output/'summary.json').write_text(payload)
        print(json.dumps({'passed':True, 'output':str(output), 'wall_seconds':result['wall_seconds']}), flush=True)
    except Exception as error:
        (output/'failure.json').write_text(json.dumps({'phase':phase, 'error':str(error),
            'protocol_sha256':args.protocol_sha, 'wall_seconds':time.monotonic()-started}, indent=2)+'\n')
        raise


if __name__ == '__main__':
    main()
