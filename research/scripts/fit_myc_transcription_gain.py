"""Fit one resting-rate-preserving MYC promoter gain to the seen MCF10A RNA series."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.myc_transcription import apply_myc_gain_sbml, anchored_rates, HILL_EXPONENT, HALF_OCCUPANCY_NM
from vhcell.signaling import LIGANDS

SOURCE = ROOT / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
TRAINING = ROOT / 'results/gse69822_regulated_rna_score.json'
MEMORY = ROOT / 'results/dusp6_memory_candidate.json'
OUTPUT = ROOT / 'results/myc_transcription_gain_fit.json'
PINS = {
    SOURCE: 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c',
    TRAINING: '8d6b959af664911ae81cad78d81ced8ef8613160994d1f826ca4e444c56e7886',
    MEMORY: 'a9d63e69f3a2c0955228e0aff9a70491b981d188893ea320e0310bcc7e128a8a',
}
MINUTES = np.array([0, 15, 40, 90, 180, 300])
TRACKED = ('m_MYC', 'bCATENINnuc', 'ag_MYC', 'ig_MYC', 'cMyc', 'm_CCND1', 'm_CCND2', 'm_CCND3')


def fit_gain(predicted_fold, observed_fold, indices):
    """Minimize squared log2 errors only at included times, explicitly testing bounds."""
    def objective(fraction):
        residual = np.log2(predicted_fold(fraction)[indices] / observed_fold[indices])
        return float(residual @ residual)
    optimum = minimize_scalar(objective, bounds=(0., 1.), method='bounded', options={'xatol': 1.e-6})
    if not optimum.success:
        raise ValueError('MYC gain optimization failed')
    return float(min((0., optimum.x, 1.), key=objective))


def solve(rhs, fraction, tolerance):
    from vhcell.signaling_sparse import integrate_sparse

    # These parameters do not change the states or structural sparsity. Every
    # integration starts at the saved initial concentrations in ConcentrationRHS.
    basal, inducible = anchored_rates(fraction)
    rhs.roadrunner['k2820_1'] = basal
    rhs.roadrunner['k2820_2'] = inducible
    solution = integrate_sparse(rhs, MINUTES * 60., relative_tolerance=tolerance,
                                absolute_tolerance=1.e-12, jacobian_mode='fixed')
    if not solution['success'] or not solution['all_finite'] or len(solution['trajectory']) != len(MINUTES):
        raise ValueError('Incomplete full-network MYC integration: ' + solution['message'])
    concentrations = {name: solution['trajectory'][:, solution['columns'].index(name)].copy()
                      for name in TRACKED}
    if np.any(concentrations['m_MYC'] <= 0):
        raise ValueError('Nonpositive quantitative MYC RNA')
    return concentrations


def main():
    from vhcell.dusp6_feedback import build_feedback_sbml
    from vhcell.signaling_sparse import ConcentrationRHS, integrate_sparse

    for path, expected in PINS.items():
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Unexpected input: ' + path.name)
    trained = json.loads(TRAINING.read_text())
    if trained['series'] != 'GSE69822' or trained['minutes'] != MINUTES.tolist():
        raise ValueError('Training series or observation times changed')
    observed = np.asarray(trained['genes']['MYC']['fold'])
    source = SOURCE.read_text()
    parent = build_feedback_sbml(source, Dusp6Memory(**json.loads(MEMORY.read_text())['parameters']))
    apply_myc_gain_sbml(parent, 1.)
    ligands = {ligand: 1.56 if ligand == 'E' else 0. for ligand in LIGANDS}
    rhs = ConcentrationRHS(parent, ligands)
    indices = np.arange(1, len(MINUTES))

    @lru_cache(maxsize=None)
    def states(fraction):
        return solve(rhs, fraction, 1.e-7)

    def predicted(fraction):
        rna = states(fraction)['m_MYC']
        return rna / rna[0]

    fraction = fit_gain(predicted, observed, indices)
    print('Locked MYC fraction', fraction, 'RNA folds', predicted(fraction).tolist(), flush=True)
    # Independent compile of the serialized, surgery-only candidate at tighter tolerance.
    candidate = apply_myc_gain_sbml(parent, fraction)
    check_rhs = ConcentrationRHS(candidate, ligands)
    tight_solve = integrate_sparse(check_rhs, MINUTES * 60., relative_tolerance=1.e-9,
                                   absolute_tolerance=1.e-12, jacobian_mode='fixed')
    if not tight_solve['success'] or not tight_solve['all_finite']:
        raise ValueError('Tight MYC integration failed')
    tight_rna = tight_solve['trajectory'][:, tight_solve['columns'].index('m_MYC')]
    tight_fold = tight_rna / tight_rna[0]
    discrepancy = float(np.max(np.abs(np.log2(tight_fold / predicted(fraction)))))
    if discrepancy > .001:
        raise ValueError('MYC gain fit did not transfer to the serialized candidate at tight precision')
    leave_one = []
    for index in indices:
        refit = fit_gain(predicted, observed, indices[indices != index])
        held = float(predicted(refit)[index])
        leave_one.append(dict(minute=int(MINUTES[index]), gain_fraction=refit,
                              held_prediction_fold=held, observed_fold=float(observed[index]),
                              absolute_log2_error=float(abs(np.log2(held / observed[index])))))
        print('Held minute', MINUTES[index], 'fraction', refit, flush=True)
    comparisons = {'native_gain': predicted(1.), 'zero_gain': predicted(0.), 'fitted': tight_fold,
                   'no_change': np.ones(len(MINUTES)),
                   'previous_observation': np.r_[observed[0], observed[:-1]]}
    scores = {}
    for label, folds in comparisons.items():
        errors = np.log2(folds[indices] / observed[indices])
        scores[label] = dict(fold=folds.tolist(), mean_absolute_log2_error=float(np.mean(abs(errors))),
                             sum_squared_log2_error=float(errors @ errors))
    mechanisms = {}
    for label, gain in [('native_gain', 1.), ('fitted', fraction), ('zero_gain', 0.)]:
        pools = states(gain)
        bound_ratio = (pools['bCATENINnuc'] / HALF_OCCUPANCY_NM) ** HILL_EXPONENT
        occupancy = bound_ratio / (1. + bound_ratio)
        basal, inducible = anchored_rates(gain)
        mechanisms[label] = dict(concentrations_nM={k: v.tolist() for k, v in pools.items()},
                                 beta_catenin_Hill_occupancy=occupancy.tolist(),
                                 myc_birth_nM_per_second=(pools['ag_MYC'] * (basal + inducible * occupancy)).tolist())
    basal, inducible = anchored_rates(fraction)
    report = dict(training_series='GSE69822', lineage='MCF10A', ligand='EGF', dose_nM=1.56,
                  minutes=MINUTES.tolist(), observed_fold=observed.tolist(), observed_gene='MYC',
                  objective='Equal squared log2 fold errors at five post-dose times',
                  normalization='Within gene and trajectory relative to time zero', full_network_states=len(rhs.species),
                  parent_sha256=sha256(parent.encode()).hexdigest(),
                  variant_sha256=sha256(candidate.encode()).hexdigest(),
                  input_sha256={str(path.relative_to(ROOT)): digest for path, digest in PINS.items()},
                  gain_fraction=fraction, parameters={'k2820_1': basal, 'k2820_2': inducible},
                  comparison=scores, leave_one_time_point_out=leave_one,
                  leave_one_time_mean_absolute_log2_error=float(np.mean([x['absolute_log2_error'] for x in leave_one])),
                  maximum_precision_difference_log2=discrepancy,
                  full_training_solves=states.cache_info().misses, mechanism=mechanisms)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
