"""Fit formerly constitutive RNA promoters on the matched GSE282654 endpoint."""
import argparse
from hashlib import sha256

import numpy as np
from scipy.optimize import brentq

from fit_erk_rna_response import solve
from forecast_combined_cell_cycle import combined_model
from native_rna_coverage import RESULTS, read, write
from vhcell.e2f_cycle_promoters import DRIVER
from vhcell.flat_rna_promoters import LIMIT, PANEL_SHA, PARENT_SHA, apply_flat_promoters, constitutive_rates, gain_id
from vhcell.preincubation import add_ligand_bolus, preincubate
from vhcell.signaling import LIGANDS
from vhcell.signaling_sparse import ConcentrationRHS

PANEL_FILE = 'mixed_cycle_all_native_24h.json.gz'
TRAIN_FILE = 'native_rna_141_score.json.gz'
PINS = {PANEL_FILE:'8f12c069d5576f16e2784de69cd93e5ed21cf4a98601c1cd6fd5302bc23b9916',
        TRAIN_FILE:'ac207ef21c0c71838d29f662163545e5d7fdf5632154395bbe9cab135af755d0'}
STRENGTH = {'flat90_shrunk': .5, 'flat90_full': 1.}


def development_targets():
    for name, expected in PINS.items():
        if sha256((RESULTS/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen development evidence differs for '+name)
    baseline = read(RESULTS/PANEL_FILE)['groups']['remaining_untrained_genes']['joint_log2']
    measured = read(RESULTS/TRAIN_FILE)['genes']
    return {g: None if g == 'CDH1' else measured[g]['observed_log2']
            for g in sorted(baseline) if abs(baseline[g]) < 1e-5}


def endpoint_log2(gain, initial, treated, control):
    def endpoint(weighted_birth, activity):
        return initial + weighted_birth @ np.exp(gain * activity)
    return np.log2(endpoint(*treated)/endpoint(*control))


def bounded_gain(target, initial, treated, control):
    def residual(gain):
        return endpoint_log2(gain, initial, treated, control) - target
    low, high = residual(-LIMIT), residual(LIMIT)
    if low * high <= 0:
        return brentq(residual, -LIMIT, LIMIT, xtol=1e-10)
    return -LIMIT if abs(low) <= abs(high) else LIMIT


def calibrate(arm):
    observed = development_targets()
    genes = list(observed)
    fraction = STRENGTH[arm]
    gains = dict.fromkeys(genes, 0.)
    parent, _ = combined_model()
    rates = constitutive_rates(parent, genes)
    rhs = ConcentrationRHS(apply_flat_promoters(parent, gains), dict.fromkeys(LIGANDS, 0.))
    m_indices = [rhs.species.index('m_'+g) for g in genes]
    p_indices = [rhs.species.index('ag_'+g) for g in genes]
    activity_index = rhs.species.index(DRIVER)
    birth = np.array([rates[g][1] for g in genes])
    loss = np.array([rates[g][2] for g in genes])
    # Four Gauss-Legendre nodes per half hour integrate each native decaying
    # birth history. The independently integrated RNA endpoints test this identity.
    horizon = 24*3600
    nodes, weights = np.polynomial.legendre.leggauss(4)
    seconds = (np.arange(48)[:,None]*1800 + (nodes+1)*900).ravel()
    weights = np.tile(weights*900, 48)
    survival = birth[:,None] * np.exp(-loss[:,None]*(horizon-seconds)) * weights
    iterations = []
    for iteration in range(30):
        for gene in genes:
            if gene != 'CDH1':
                rhs.roadrunner[gain_id(gene)] = gains[gene]
        prepared = preincubate(rhs, 18*3600, rtol=1e-9, atol=1e-14).y[:,-1]
        remaining = prepared[m_indices] * np.exp(-loss*horizon)
        histories, endpoints = {}, {}
        for label, dose in [('EGF',1.56),('PBS',0.)]:
            response = solve(rhs, add_ligand_bolus(rhs.species, prepared, 'E', dose), [0,1440], 1e-9, dense=True)
            states = response.sol(seconds)
            activity = states[activity_index]/rhs.roadrunner['dusp6_activity_scale']
            histories[label] = [(row, activity) for row in survival*states[p_indices]]
            endpoints[label] = response.y[m_indices,-1]
        actual = np.log2(endpoints['EGF']/endpoints['PBS'])
        if not np.isfinite(actual).all():
            raise ValueError('Invalid simulated training ratio')
        updated = dict(gains)
        integral_errors = []
        for i, gene in enumerate(genes):
            args = remaining[i], histories['EGF'][i], histories['PBS'][i]
            integral_errors.append(abs(actual[i]-endpoint_log2(gains[gene], *args)))
            if observed[gene] is not None:
                updated[gene] = bounded_gain(fraction*observed[gene], *args)
        if max(integral_errors) > 2e-4:
            raise ValueError(f'Survival quadrature failed RNA endpoint replay: {max(integral_errors)}')
        largest_update = max(abs(updated[g]-gains[g]) for g in genes)
        iterations.append(dict(iteration=iteration, maximum_gain_update=largest_update,
                               maximum_integral_error_log2=float(max(integral_errors))))
        print(arm, iterations[-1], flush=True)
        if largest_update < .001:
            break
        gains = updated
    else:
        raise ValueError('Coupled promoter calibration did not converge in 30 iterations')
    fitted = apply_flat_promoters(parent, gains)
    prediction = dict(zip(genes, map(float, actual)))
    clipped = [g for g in genes if abs(gains[g]) == LIMIT]
    resolved = [g for g in genes if observed[g] is not None]
    return dict(arm=arm, strength=fraction, training_series='GSE282654', reference='time-matched PBS, 24h',
                input_sha256=PINS, panel_sha256=PANEL_SHA, parent_sha256=PARENT_SHA,
                sbml_sha256=sha256(fitted.encode()).hexdigest(), quarantined={'CDH1':'FZR1/cadherin mismatch'},
                gains=gains, predicted_log2=prediction, observed_log2=observed, clipped=clipped,
                iterations=iterations, converged=largest_update<.001,
                training_mae_log2=float(np.mean([abs(prediction[g]-observed[g]) for g in resolved])))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=STRENGTH)
    arm = p.parse_args().arm
    write(RESULTS/(arm+'_fit.json.gz'), calibrate(arm))
