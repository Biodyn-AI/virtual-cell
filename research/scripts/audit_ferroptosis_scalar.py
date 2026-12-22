#!/usr/bin/env python3
"""Replay saved C13 scalar evidence without solving roots or integrating an ODE."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/'models/ferroptosis_scalar_protocol_v2.json'
PLAN_SHA = '01391b3cbf6de43bd0fb0bb034ef918e74e861edfc9423e381b8d729339addc5'
RUN = ROOT/'runs/ferroptosis_scalar_v1'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def demand(condition, message):
    if not condition:
        raise ValueError(message)


def rhs_and_slope(x, n, stimulus):
    # Independently transcribed from the authenticated MATLAB equation.
    # Positive Hill denominators make these direct rational evaluations safe.
    pn, dn = x**n+1., x**3+8.
    rhs = .1-.26*x+1.2*x**n/pn-12.*x/((1.+stimulus)*dn)
    slope = -.26+1.2*n*x**(n-1)/pn**2-12.*(8.-2.*x**3)/((1.+stimulus)*dn**2)
    return rhs, slope


def relative_difference(left, right):
    return float(np.max(abs(left-right)/(1e-8+1e-5*np.maximum(abs(left), abs(right)))))


def main():
    started = time.monotonic()
    demand(digest(PLAN) == PLAN_SHA, 'Reviewed protocol changed')
    plan = json.loads(PLAN.read_text())
    def authenticate():
        demand(digest(PLAN) == PLAN_SHA, 'Protocol changed')
        for name, checksum in plan['input_sha256'].items():
            demand(digest(ROOT/name) == checksum, 'Input changed: '+name)
    authenticate()
    summary = json.loads((RUN/'summary.json').read_text())
    manifest = json.loads((RUN/'manifest.json').read_text())
    exit_record = json.loads((ROOT/'runs/ferroptosis_scalar_v1.exit.json').read_text())
    demand(manifest == {'protocol_sha256':PLAN_SHA, 'protocol':plan}, 'Manifest does not preserve frozen protocol')
    demand(summary['protocol_sha256'] == PLAN_SHA and summary['passed_source_equation_checks'], 'Run did not accept this plan')
    for name, checksum in summary['artifact_sha256'].items():
        demand(digest(RUN/name) == checksum, 'Retained artifact changed: '+name)
    with np.load(RUN/'source_grid.npz', allow_pickle=False) as saved:
        demand(set(saved.files) == {'stimulus','n_positive','root_count','LSS','USS','HSS'}, 'Grid schema changed')
        stimulus, exponents = saved['stimulus'], saved['n_positive']
        counts = saved['root_count']
        low, middle, high = [saved[name] for name in ['LSS','USS','HSS']]
    doses = np.array([0.,.15,.3,.6,1.25,2.5,5.,10.])
    expected_grid = np.unique(np.concatenate((10.*(doses/(3.+doses)), np.arange(60,199)/20., np.arange(3,3001)/1000.)))
    demand(np.array_equal(stimulus, expected_grid) and stimulus.shape == (3143,), 'Input grid differs from source contract')
    demand(np.array_equal(exponents, [3,2,1]), 'Hill exponent order changed')
    demand(all(array.shape == (3,3143) for array in [counts,low,middle,high]), 'Saved grid dimensions changed')
    demand(np.all(np.isin(counts, [1,3])), 'Unresolved saved root count')
    residual_max, slope_min, root_total = 0., float('inf'), 0
    records = []
    for row, n in enumerate(exponents):
        one, three = counts[row] == 1, counts[row] == 3
        demand(np.all(np.isfinite(low[row,three])) and np.all(np.isfinite(middle[row,three])) and np.all(np.isfinite(high[row,three])), 'Three-root branch missing')
        demand(np.all(low[row,three] < middle[row,three]) and np.all(middle[row,three] < high[row,three]), 'Three-root rank changed')
        demand(np.all(high[row,three]-low[row,three] >= 1e-4), 'Source display-collapse case was not retained separately')
        demand(np.all(np.isnan(middle[row,one])), 'Single-root middle branch not masked')
        single = np.where(np.isfinite(low[row,one]), low[row,one], high[row,one])
        demand(np.all(np.isfinite(single)), 'Single root missing from both display branches')
        demand(np.array_equal(np.isfinite(low[row,one]), single <= 1.), 'Low mask differs from ordered source mask')
        demand(np.array_equal(np.isfinite(high[row,one]), single >= 1.), 'High mask differs from ordered source mask')
        per_row = [(single, stimulus[one], -1)]
        per_row += [(branch[row,three], stimulus[three], sign) for branch,sign in [(low,-1),(middle,1),(high,-1)]]
        for roots, inputs, sign in per_row:
            demand(np.all((roots >= 0.) & (roots <= 5.)), 'Root outside analytic nonnegative bound')
            rhs, slope = rhs_and_slope(roots, int(n), inputs)
            residual = abs(rhs)/(1.+.1+1.2+(.26+1.5)*roots)
            demand(np.all(residual <= 1e-10), 'Direct original RHS residual failed')
            demand(np.all(np.sign(slope) == sign), 'Direct phase-line stability failed')
            residual_max = max(residual_max, float(np.max(residual, initial=0.)))
            slope_min = min(slope_min, float(np.min(abs(slope), initial=np.inf)))
            root_total += len(roots)
        multistable = stimulus[three]
        record = {'n_positive':int(n),'one_root_points':int(one.sum()),'three_root_points':int(three.sum()),'three_root_sampled_stimulus_range':None if not len(multistable) else [float(multistable[0]),float(multistable[-1])]}
        records.append(record)
    demand(records == summary['sweeps'], 'Sweep summary differs from retained arrays')
    demand(abs(residual_max-summary['maximum_scaled_original_RHS_root_residual']) <= 1e-15, 'Root residual summary mismatch')
    demand(np.isclose(slope_min, summary['minimum_absolute_root_slope'], rtol=1e-12), 'Slope summary mismatch')
    with np.load(RUN/'scalar_ODE_checks.npz', allow_pickle=False) as saved:
        times = saved['times_source_units']
        demand(np.array_equal(times,np.linspace(0.,300.,301)), 'ODE time grid changed')
        expected_keys = {'times_source_units'}
        replay = []
        minimum_state = float('inf')
        for case in summary['ODE_checks']:
            prefix = str(case['dose_source_uM'])+'_'+case['initial_region']
            names = [prefix+'_'+suffix for suffix in ['RK45','RK45_tight','BDF']]
            expected_keys.update(names)
            standard, tight, bdf = [saved[name] for name in names]
            demand(all(a.shape == (301,) and np.all(np.isfinite(a)) for a in [standard,tight,bdf]), 'ODE shape/finiteness failed')
            minimum_state = min(minimum_state, *[float(np.min(a)) for a in [standard,tight,bdf]])
            demand(all(a[0] == case['initial_AU'] for a in [standard,tight,bdf]), 'Initial scalar state changed')
            dose, target = case['dose_source_uM'], case['target_equilibrium_AU']
            force, slope = rhs_and_slope(target, 3, 10.*dose/(3.+dose))
            demand(abs(force) < 1e-10 and slope < 0., 'Terminal target is not a stable source equilibrium')
            scores = [relative_difference(standard,tight),relative_difference(bdf,tight),abs(float(tight[-1])-target)/(1e-6+1e-5*abs(target))]
            fields = ['standard_tight_normalized_error','cross_method_normalized_error','terminal_normalized_error']
            demand(max(scores) <= 1., 'Retained ODE convergence or terminal criterion failed')
            demand(all(np.isclose(value,case[field],rtol=1e-12,atol=1e-15) for value,field in zip(scores,fields)), 'ODE score summary mismatch')
            replay.append({'case':prefix,**dict(zip(fields,scores))})
        demand(set(saved.files) == expected_keys and len(replay) == 8, 'Retained ODE case schema changed')
    demand(minimum_state >= -1e-10, 'Retained negative scalar state')
    demand(all(0. <= e <= 1. for e in summary['analytic_ODE_normalized_errors'].values()), 'Reported analytic control failed')
    # The runner retained only linear-control error summaries. Independent
    # numerical replay of those two trajectories is not claimed here.
    authenticate()
    result = {'passed':True,'protocol_sha256':PLAN_SHA,'audit_script_sha256':digest(Path(__file__)),
        'input_sha256':plan['input_sha256'],'artifact_sha256':{p.name:digest(p) for p in RUN.iterdir() if p.is_file()},
        'exit_record_sha256':digest(ROOT/'runs/ferroptosis_scalar_v1.exit.json'), 'exit_record':exit_record,
        'retained_case_count':int(counts.size),'retained_distinct_roots_checked':root_total,
        'independent_direct_original_RHS_maximum_scaled_residual':residual_max,'independent_minimum_absolute_root_slope':slope_min,
        'source_branch_masks_and_phase_line_signs_pass':True,'sweeps_recomputed_from_retained_arrays':records,
        'ODE_replayed_scores':replay,'minimum_retained_ODE_state_AU':minimum_state,
        'analytic_control_summary_within_preregistered_bounds':True,
        'analytic_control_trajectories_retained':False,'analytic_control_score_recomputed_from_trajectory':False,
        'new_root_solves':0,'new_ODE_integrations':0,'legacy_MAT_numeric_values_read':False,
        'source_or_accepted_result_edits':False,
        'scope':'Saved numerical simple-root and scalar ODE evidence only; no exact completeness, native MATLAB curve, physical time, spatial wave, death or experimental validation claim.',
        'wall_seconds':time.monotonic()-started}
    out = ROOT/'results/ferroptosis_scalar_retained_audit_v1.json'
    with out.open('x') as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
        handle.write('\n')
    print(json.dumps({'passed':True,'receipt':str(out),'sha256':digest(out),'roots_checked':root_total,'wall_seconds':result['wall_seconds']}))


if __name__ == '__main__':
    main()
