"""Run three prespecified MYC protein scenarios with live signaling and finite translation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from audit_myc_protein_turnover import AVOGADRO, protein_balance
from vhcell.myc_protein_kinetics import SCENARIOS, apply_myc_protein_kinetics_sbml, kinetic_scales

MODEL_DIGESTS = {
    'current':'b4a85772d72180a4caf36ab51e6f798c11c9faa7c037d57d36d11c51c9625cef',
    'turnover_only':'5eee3def91c529e6db0b2633be82b871337b6bada9b1fd3fa1da8cde61152a93',
    'turnover_balanced':'0a3c1c93dea4411656d1530a748345320091da38c5f449ec0f14008357c37387',
}
NUCLEUS_L = 1.75e-12
CYTOPLASM_L = 5.25e-12


def selected_model():
    from vhcell.dusp6_feedback import build_feedback_sbml
    from vhcell.dusp6_memory import Dusp6Memory
    from vhcell.ieg_variants import apply_expression_revision

    directory = ROOT / 'results'
    memory = json.loads((directory / 'dusp6_memory_candidate.json').read_text())
    source = (ROOT / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml').read_text()
    dusp6 = build_feedback_sbml(source, Dusp6Memory(**memory['parameters']))
    return apply_expression_revision(dusp6, 'myc_only', directory)[0]


def make_rhs(parent, scenario):
    from vhcell.signaling import LIGANDS
    from vhcell.signaling_sparse import ConcentrationRHS

    sbml = apply_myc_protein_kinetics_sbml(parent, scenario)
    if sha256(sbml.encode()).hexdigest() != MODEL_DIGESTS[scenario]:
        raise ValueError('Unexpected MYC protein scenario SBML')
    return sbml, ConcentrationRHS(sbml, {name:0. for name in LIGANDS})


def integrate(rhs, initial, minutes, rtol):
    from vhcell.signaling_sparse import BoundedSparseJacobian

    signal = solve_ivp(rhs, (0., minutes[-1]*60.), initial, method='BDF', jac=BoundedSparseJacobian(rhs),
                       rtol=rtol, atol=1.e-12, dense_output=True)
    if not signal.success or signal.t[-1] != minutes[-1]*60. or not np.isfinite(signal.y).all():
        raise ValueError('Incomplete source trajectory: '+signal.message)
    return signal


def record_protein_rna(signal, species, minutes):
    states = signal.sol(minutes*60.)
    protein = states[species.index('cMyc')]
    rna = states[species.index('m_MYC')]
    if min(protein) <= 0 or min(rna) <= 0:
        raise ValueError('Cannot score a nonpositive protein or RNA trajectory')
    return dict(protein_copies=(protein*1.e-9*NUCLEUS_L*AVOGADRO).tolist(),
                protein_fold=(protein/protein[0]).tolist(), rna_fold=(rna/rna[0]).tolist())


def modeled_start(rhs, law, scenario):
    initial = dict(zip(rhs.species, rhs.initial_state))
    loss, _ = kinetic_scales(scenario)
    birth = law['kappa']*initial['m_MYC']*initial['EIF4E']/(law['Km']+initial['EIF4E'])
    return protein_balance(protein_nM=initial['cMyc'], cytoplasm_L=CYTOPLASM_L, nucleus_L=NUCLEUS_L,
                           birth_cytoplasm_nM_per_s=birth, loss_coefficient_per_s=loss*.0003850818)


def simulate():
    import predict_egf_glycolysis as energy
    import simulate_ieg_translation_metabolism as finite
    from run_ieg_translation_demand import audit_laws
    from vhcell.ieg_translation_demand import integrate_births

    parent = selected_model()
    ledger, ledger_sha = finite.load_reference_ledger()
    _, _, lengths, initial_finite = finite.funding_inputs(parent, ledger)
    if sha256((ROOT/energy.RAW).read_bytes()).hexdigest() != energy.PINS[energy.RAW]:
        raise ValueError('Finite starting stocks changed')
    archived = json.loads((ROOT / 'results/myc_only_finite_translation_metabolism.json').read_text())
    minutes = np.asarray(archived['minutes'],dtype=float)
    report = dict(protocol='1.56 nM EGF and vehicle with original stocks, independent reference-chains funded',
                  minutes=minutes.tolist(), reference_ledger_sha256=ledger_sha, MANE_residues=lengths,
                  finite_currency='Source drives metabolism one-way, proxy NTP/NDP, inert PPi, MANE sequences',
                  scenarios={})
    for scenario in SCENARIOS:
        sbml, rhs = make_rhs(parent, scenario)
        laws = audit_laws(sbml)
        balance = modeled_start(rhs, laws['MYC'], scenario)
        item = dict(sbml_sha256=MODEL_DIGESTS[scenario], starting_balance=balance, arms={},
                    fixed_input_equilibrium_start={})
        report['scenarios'][scenario] = item
        for arm,dose in [('vehicle',0.),('EGF',1.56)]:
            initial = rhs.initial_state.copy()
            initial[rhs.species.index('E')] = dose
            for grade in ('standard','tight'):
                signal = integrate(rhs, initial, minutes, energy.PRECISIONS[grade][0])
                outputs = record_protein_rna(signal, rhs.species, minutes)
                states, stats = finite.funding_simulation(signal, rhs.species, laws, lengths, initial_finite[grade],
                                                           grade, True, minutes)
                if grade == 'standard':
                    coarse_states, coarse_outputs = states, outputs
            stock_error = energy.scaled(np, coarse_states[:28], states[:28], 1.e-10)
            meter_error = energy.scaled(np, coarse_states[28:], states[28:], 1.e-26)
            reporter_error = max(np.max(abs(np.log2(np.asarray(outputs[k])/coarse_outputs[k])))
                                 for k in ('protein_fold','rna_fold'))
            if max(stock_error,meter_error) > 1 or reporter_error > .001:
                raise ValueError('Finite stocks, gross births or source reporter unresolved')
            if scenario == 'current':
                frozen = np.asarray(archived['arms'][arm]['loads']['three_genes']['tight_states'])
                if not np.allclose(states, frozen, rtol=1.e-6, atol=1.e-28):
                    raise ValueError('Current-kinetics finite baseline failed to replay')
            births = integrate_births(signal.sol, rhs.species, laws, minutes*60., 8)
            for gene in finite.GENES:
                if np.max(abs(states[finite.NAMES.index(gene+'_meter'),1:]/births[gene][1:]-1)) > 1.e-5:
                    raise ValueError('Finite birth meters disagree with independent quadrature')
            funding = {name:states[finite.NAMES.index(name)].tolist() for name in
                       ('ATP','ADP','AMP','NTP','NDP','Lactate','PPi_accounting')}
            item['arms'][arm] = dict(**outputs, finite_stocks_M=funding, MYC_chains=(births['MYC']*AVOGADRO).tolist(),
                                    precision_max_log2=float(reporter_error),
                                    precision_max_scaled_finite=float(max(stock_error,meter_error)),
                                    conserved_pools=stats['conservation'], min_currency_M=stats['min_currency_M'])
            # Secondary normalization sensitivity: each variant starts at its
            # own expected protein balance with the initial RNA and EIF4E fixed.
            if scenario != 'current':
                initial[rhs.species.index('cMyc')] = balance['fixed_input_equilibrium_nM']
                signal = integrate(rhs, initial, minutes, 1.e-9)
                item['fixed_input_equilibrium_start'][arm] = record_protein_rna(signal, rhs.species, minutes)
        rhs.roadrunner['k102_1'] = 0.
        chase_minutes = np.array([0.,10.,20.,40.])
        chase = integrate(rhs, rhs.initial_state.copy(), chase_minutes, 1.e-9)
        folds = record_protein_rna(chase, rhs.species, chase_minutes)['protein_fold']
        if not np.allclose(folds, 2.**(-chase_minutes/balance['half_life_min']), rtol=1.e-7, atol=1.e-9):
            raise ValueError('MYC tracer half-life differs from native loss')
        item['chase'] = dict(minutes=chase_minutes.tolist(), remaining_fold=folds)
        print('Validated',scenario,flush=True)
    for key in ('arms','fixed_input_equilibrium_start'):
        first, second = [report['scenarios'][s][key] for s in ('turnover_only','turnover_balanced')]
        def contrast(arm):
            return np.asarray(arm['EGF']['protein_copies'])/arm['vehicle']['protein_copies']
        report[key+'_max_abs_log2_difference_between_slow_scenarios'] = {
            'EGF_over_own_time_zero':float(np.max(abs(np.log2(np.asarray(first['EGF']['protein_fold'])/second['EGF']['protein_fold'])))),
            'matched_EGF_over_vehicle':float(np.max(abs(np.log2(contrast(first)/contrast(second))))),
        }
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    output = parser.parse_args().out
    if output.exists():
        raise FileExistsError(output)
    report = simulate()
    with output.open('x') as stream:
        json.dump(report, stream, separators=(',',':'), allow_nan=False)
        stream.write('\n')
