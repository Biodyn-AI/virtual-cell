"""Test a conditional ERK-dependent MYC half-life against two paired human-cell assays."""
from math import exp, expm1, isfinite, log, log2
from pathlib import Path
from statistics import mean

from scipy.integrate import solve_ivp

from score_flat90_transfer import RESULTS, read_json, save, sha


def intervals(clocks):
    spans = [b-a for a, b in zip(clocks, clocks[1:])]
    if not spans or any(not isfinite(d) or d <= 0 for d in spans):
        raise ValueError('Strictly increasing, finite observation times required')
    return spans


def effective_production(clocks, protein, half_life):
    """Constant source producing the same interval endpoints at fixed first-order loss."""
    spans = intervals(clocks)
    if len(protein) != len(clocks) or not all(isfinite(p) and p > 0 for p in protein):
        raise ValueError('A positive protein value is required at every clock')
    if not isfinite(half_life) or half_life <= 0:
        raise ValueError('Positive basal half-life required')
    clearance = log(2)/half_life
    return [(last-first*exp(-clearance*d)) / -expm1(-clearance*d)
            for first, last, d in zip(protein, protein[1:], spans)]


def integrate_clearance(clocks, signal, production, half_life, elasticity):
    """Integrate normalized protein with linear kinase interpolation inside each interval."""
    spans = intervals(clocks)
    if len(signal) != len(clocks) or not all(isfinite(q) and q > 0 for q in signal):
        raise ValueError('A positive paired kinase value is required at every clock')
    if len(production) != len(spans) or not all(isfinite(s) and s >= 0 for s in production):
        raise ValueError('A nonnegative source is required for each time interval')
    if not isfinite(half_life) or half_life <= 0 or not isfinite(elasticity) or elasticity < 0:
        raise ValueError('Invalid protein half-life or kinase elasticity')
    basal_clearance = log(2)/half_life
    protein = [1.]
    for duration, left, right, source in zip(spans, signal, signal[1:], production):
        def derivative(t, amount):
            kinase = left + (right-left)*t/duration
            return basal_clearance*(source-amount/kinase**elasticity)

        solution = solve_ivp(derivative, (0, duration), [protein[-1]], method='DOP853',
                             t_eval=[duration], rtol=1e-11, atol=1e-12)
        if not solution.success:
            raise RuntimeError(solution.message)
        protein.append(float(solution.y[0,-1]))
    return protein


def compare(curve, observed):
    return dict(fold=curve, mae_fold=mean(abs(p-o) for p,o in zip(curve[1:], observed[1:])),
                mae_log2=mean(abs(log2(p/o)) for p,o in zip(curve[1:], observed[1:])))


def audit():
    files = dict(kappler='kappler_gefitinib_protein_observations.json', grid='egfr_receptor_activity_grid.json.gz',
                 calibration='egfr_receptor_only_calibration.json.gz', gross_erk='gross_rppa_erk_score.json',
                 gross_myc='gross_myc_protein_kinetics_score.json', gross_rna='myc_late_rna_evaluation.json',
                 mclean_rna='myc_late_independent_rna_forecast.json', two_study='myc_two_study_24h_protein.json')
    hashes = {k:sha(RESULTS/name) for k,name in files.items()}
    inputs = {k:read_json(RESULTS/name) for k,name in files.items()}
    grid, fit, assay = inputs['grid'], inputs['calibration'], inputs['kappler']
    if fit['grid_sha256'] != hashes['grid']:
        raise ValueError('The receptor calibration used a different frozen grid')
    model = grid['models'][fit['selected_residual']]['protein_folds']
    clocks = assay['minutes']
    slots = [grid['minutes'].index(t) for t in clocks]
    predicted_myc = [model['MYC'][i] for i in slots]
    predicted_erk = [model['ppERK'][i] for i in slots]
    measured_myc = assay['series']['MYC']['own_T0_fold']
    measured_erk = assay['series']['ppERK']['own_T0_fold']
    sources = {'native_effective':effective_production(clocks, predicted_myc, 10), 'constant':[1.]*(len(clocks)-1)}
    scenarios = {}
    for driver,signal in [('measured',measured_erk), ('simulated',predicted_erk)]:
        for name,source in sources.items():
            for half_life in (10,20):
                for elasticity in (0,.5,1,2):
                    key = f'{driver}-{name}-half{half_life}-elasticity{elasticity:g}'
                    fold = integrate_clearance(clocks, signal, source, half_life, elasticity)
                    scenarios[key] = compare(fold, measured_myc)
    gross = inputs['gross_myc']
    gross_points = inputs['gross_erk']['timepoints']
    if [p['hours'] for p in gross_points] != gross['hours']:
        raise ValueError('Gross protein clocks disagree')
    gross_endpoints = {}
    for hour, measured_log, point in zip(gross['hours'],gross['observed_log2_egf_over_pbs'],gross_points):
        gross_endpoints[hour] = dict(measured_protein_fold=2**measured_log, measured_erk_fold=point['observed_fold'])
    for row in inputs['gross_rna']['groups']['primary']:
        entry = gross_endpoints[row['hour']]
        entry['measured_RNA_fold'] = row['RNA_fold']
        entry['RNA_times_ERK_fold'] = row['RNA_fold']*entry['measured_erk_fold']
        entry['required_ERK_if_unit_elasticity'] = entry['measured_protein_fold']/row['RNA_fold']
    gross_errors = {label:mean(abs(log2((row['measured_erk_fold'] if label=='kinase_only' else 1)/
                                        row['measured_protein_fold'])) for row in gross_endpoints.values())
                    for label in ['kinase_only','constant']}
    mclean_rna = inputs['mclean_rna']['independent_RNA']['fold']
    mclean_protein = inputs['two_study']['observed_fold']['McLean_TMT']
    return dict(sources_sha256=hashes, script_sha256=sha(Path(__file__)), clocks=clocks,
                receptor_selected_residual=fit['selected_residual'], measured_erk=measured_erk,
                measured_myc=measured_myc, simulated_erk=predicted_erk, native=compare(predicted_myc, measured_myc),
                constant=compare([1.]*len(clocks), measured_myc), inferred_native_source=sources['native_effective'],
                scenarios=scenarios, gross=gross_endpoints, gross_all_five_mae_log2=gross_errors,
                mclean_24h=dict(measured_RNA_fold=mclean_rna,measured_protein_fold=mclean_protein,
                                required_ERK_if_unit_elasticity=mclean_protein/mclean_rna))


if __name__ == '__main__':
    save(RESULTS/'myc_signal_dependent_clearance.json.gz', audit())
