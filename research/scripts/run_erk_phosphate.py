#!/usr/bin/env python3
"""Register/run three observation-only native ERK phosphate-ledger traces."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from vhcell.erk_phosphate import COUNTERS, NATIVE_SHA256, ledger_from_audit, simulate_phosphate_ledger
from vhcell.signaling import LIGANDS

SOURCE = 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'
AUDIT = 'results/erk_energy_boundary_audit_v1.json'
REVIEW = 'results/erk_phosphate_partition_independent_review_v1.json'
LEGACY = 'runs/dusp6_expression_v2'
CONDITIONS = ('no_EGF', 'EGF_1nM', 'EGF_1nM_tight')
CODE = ['scripts/run_erk_phosphate.py', 'tests/test_erk_phosphate.py', 'tests/test_erk_phosphate_run.py',
    'scripts/run_python.py', 'requirements.lock.txt', *['src/vhcell/'+name+'.py' for name in
    ['__init__', 'erk_phosphate', 'expression_events', 'expression_amounts', 'signaling_sparse', 'signaling']]]


def read(path): return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open('rb') as handle: return hashlib.file_digest(handle, 'sha256').hexdigest()


def relative(path):
    path = Path(path).resolve()
    if not path.is_relative_to(ROOT): raise ValueError('Only this project can own registered artifacts')
    return str(path.relative_to(ROOT))


def counter_maps(ledger):
    return [{name: float(value) for name, value in zip(ledger.reaction_ids, row) if value}
        for row in ledger.coefficients]


def source_contract():
    source = (ROOT/SOURCE).read_text(); audit, review = read(ROOT/AUDIT), read(ROOT/REVIEW)
    ledger = ledger_from_audit(source, audit)
    if (review.get('passed') is not True or review.get('source_or_model_edits') is not False
            or review.get('ATP_feedback_or_metabolic_chemistry_added') is not False
            or counter_maps(ledger) != [review['counter_reaction_coefficients'][key]
                for key in ['addition', 'dephosphorylation_release', 'phosphoprotein_loss']]):
        raise ValueError('The independent complete ERK counter partition must agree')
    return source, ledger, audit, review


def convergence(left, right):
    if (left['species'] != right['species'] or left['counters'] != right['counters']
            or not np.array_equal(left['times'], right['times'])
            or left['native_concentrations'].shape != right['native_concentrations'].shape
            or left['cumulative_phosphate_mol'].shape != right['cumulative_phosphate_mol'].shape
            or left['cumulative_phosphate_mol'].shape != (len(left['times']), 3)):
        raise ValueError('Matching native/counter/time identity and complete shapes are required')
    a, b = left['native_concentrations'][:, :-3], right['native_concentrations'][:, :-3]
    states = float(np.max(abs(a-b)/(1e-6+.005*np.maximum(abs(a), abs(b)))))
    a, b = left['cumulative_phosphate_mol'], right['cumulative_phosphate_mol']
    counters = np.max(abs(a-b)/(1e-26+1e-5*np.maximum(abs(a), abs(b))), axis=0)
    a, b = left['phosphate_inventory_mol'], right['phosphate_inventory_mol']
    inventory = float(np.max(abs(a-b)/(1e-26+1e-5*np.maximum(abs(a), abs(b)))))
    return {'all_state_maximum_normalized_error': states,
        'per_counter_maximum_normalized_error': {key: float(value) for key, value in zip(left['counters'], counters)},
        'inventory_maximum_normalized_error': inventory,
        'maximum_normalized_error': float(max(states, max(counters), inventory))}


def seal_artifacts(directory):
    expected = {'manifest.json', *[name+'.npz' for name in CONDITIONS]}
    entries = list(Path(directory).iterdir())
    if {path.name for path in entries} != expected or any(not path.is_file() or path.is_symlink() for path in entries):
        raise ValueError('The exact manifest and three retained trace archives are required')
    return {path.name: digest(path) for path in sorted(entries)}


def prepare_protocol():
    """Read/pin existing metadata and legacy traces; no engine or ODE call."""
    source, ledger, audit, review = source_contract()
    legacy = read(ROOT/LEGACY/'summary.json')
    if (legacy.get('passed') is not True or legacy.get('source_reference_code_candidate_unchanged') is not True
            or legacy['source_and_code_sha256'].get(SOURCE) != NATIVE_SHA256):
        raise ValueError('Accepted unchanged-source legacy trajectories are required')
    pins = {}
    def pin(path, expected=None):
        path = relative(path); actual = digest(ROOT/path)
        if (expected is not None and expected != actual) or (path in pins and pins[path] != actual):
            raise ValueError('Input/source hash conflict: '+path)
        pins[path] = actual
    for inherited in [audit['input_sha256'], review['input_sha256'], legacy['source_and_code_sha256']]:
        for path, checksum in inherited.items(): pin(ROOT/path, checksum)
    for path in [SOURCE, AUDIT, REVIEW, *CODE, LEGACY+'/summary.json', LEGACY+'/manifest.json']: pin(ROOT/path)
    for name in CONDITIONS:
        pin(ROOT/LEGACY/(name+'.npz'), legacy['artifact_sha256'][name+'.npz'])
        with np.load(ROOT/LEGACY/(name+'.npz'), allow_pickle=False) as archive:
            if (archive['concentrations'].shape != (241, 1200) or len(archive['species']) != 1200
                    or not np.array_equal(archive['times'], np.linspace(0, 86400, 241))):
                raise ValueError('Legacy grid/state schema changed')
    return {'schema_version': 1, 'status': 'FROZEN_FOR_REVIEW', 'registered_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Three aggregated mol activation-phosphate-equivalent observers on unchanged native ERK dynamics. No freePi state, metabolic task, energy feedback or kinetic fit.',
        'input_sha256': pins, 'source': SOURCE, 'audit': AUDIT, 'independent_partition_review': REVIEW,
        'legacy_run': LEGACY, 'native_species': 1196, 'native_reactions': len(ledger.reaction_ids),
        'counters': list(COUNTERS), 'counter_coefficients': counter_maps(ledger),
        'conditions': [{'name': name, 'EGF_initial_nM': 0 if name == 'no_EGF' else 1,
            'rtol': 1e-9 if name.endswith('tight') else 1e-7} for name in CONDITIONS],
        'duration_seconds': 86400, 'recorded_times': 241,
        'ligand_semantics': 'Native floating-species INITIAL overrides; otherligands0, no ligand clamp.',
        'solver': 'Accepted amount-coordinate Df(t,D^-1q), fixed sparse finite-difference Jacobian and BDF; native-equivalentatol1e-12nM. No native derivative row rewritten.',
        'stock': 'P=1e-9*sum(w_i*actual_volume_i*c_i), including all22ERK states. Declaredcytoplasmic ppERKnuc_pMKP1 usesitsactualCytoplasmvolume.',
        'identity': 'P(t)-P(0)=Caddition-Cdephosphorylation_release_equivalent-Cphosphoprotein_loss',
        'inventory_identity_tolerance': '1e-26mol+1e-8*max(abs(P0),abs(P(t)),sum(abs(grosscounters)))',
        'instantaneous_identity_tolerance': '1e-30mol/s+1e-12*max(sum(abs(weightedlocalstockderivatives)),sum(abs(grossrates))); opposingtransporttermssupplythecancellationscale.',
        'native_convergence_and_legacy_tolerance': '1e-6nM+0.005relative, all1196states',
        'all_counter_and_stock_convergence_tolerance': '1e-26mol+1e-5relative, all3counters andPstock',
        'named_extent_replay_tolerance': '1e-40mol/s+1e-12relative; independent engine evaluates native rates atretainedstates, no second integration.',
        'negative_native_state_allowance_nM': 1e-9, 'counter_decrease_allowance_mol': 1e-28,
        'counter_coordinate_amount_map_relative_tolerance': 1e-13,
        'gross_ownership': 'Additioncounts+deltaP; dephosphorylationcounts negative deltaP onnonloss reactions; proteinloss counts negative deltaP on22explicitpuresinks (19nonzero). Loss hasnofreePi recyclingcredit.',
        'ATP_interpretation': 'Nativek1711=0 leaves addition=vP35+vP38, each1ATP→ADP transfercount. Boundphosphate retained; no immediateATPasePi proxy or ATP-dependentrate.',
        'source_qualifications': 'DormantvP75 includedalgebraically butkeptzero; ppERK_MKP3zero/noformationkept;2-site nuclear loss macros notsplitinto inventedkineticsteps; noMAPK1/MAPK3isoformformula.',
        'maximum_output_bytes': 12*1024**2, 'maximum_project_bytes': 1024**3, 'minimum_free_disk_bytes': 1024**3,
        'external_timeout_seconds': 300, 'experimental_validation': False, 'metabolic_feedback': False,
        'native_transfer_off_control': 'Omitted; syntheticzero-transfer regression only. Frozenfour-ownerprotocolunchanged.'}


def run(protocol_path, protocol_sha, output):
    if digest(protocol_path) != protocol_sha: raise ValueError('Use the exact independently reviewed registration')
    plan = read(protocol_path)
    required = {SOURCE, AUDIT, REVIEW, *CODE, LEGACY+'/summary.json', LEGACY+'/manifest.json',
        *[LEGACY+'/'+name+'.npz' for name in CONDITIONS]}
    if plan.get('status') != 'FROZEN_FOR_REVIEW' or not required.issubset(plan['input_sha256']):
        raise ValueError('A complete frozen registration, not a draft, is required')
    def verify():
        if digest(protocol_path) != protocol_sha or any(digest(ROOT/path) != checksum for path, checksum in plan['input_sha256'].items()):
            raise ValueError('A source/code/legacy/registration input changed')
    verify()
    source, ledger, _, _ = source_contract()
    if (plan['counter_coefficients'] != counter_maps(ledger) or plan['counters'] != list(COUNTERS)
            or plan['conditions'] != [{'name': name, 'EGF_initial_nM': 0 if name == 'no_EGF' else 1,
                'rtol': 1e-9 if name.endswith('tight') else 1e-7} for name in CONDITIONS]
            or plan['duration_seconds'] != 86400 or plan['recorded_times'] != 241):
        raise ValueError('The exact counter/source condition contract changed')
    def disk_guard(extra):
        if (sum(path.stat().st_size for path in ROOT.rglob('*') if path.is_file())+extra >= plan['maximum_project_bytes']
                or shutil.disk_usage(ROOT).free-extra <= plan['minimum_free_disk_bytes']):
            raise RuntimeError('Project/free-disk budget failed before source execution')
    disk_guard(plan['maximum_output_bytes'])
    if hasattr(os, 'sched_setaffinity'): os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    output = ROOT/relative(output); output.mkdir(parents=True, exist_ok=False)
    (output/'manifest.json').write_text(json.dumps({'protocol_sha256': protocol_sha, 'protocol': plan}, indent=2)+'\n')
    import roadrunner
    times = np.linspace(0, plan['duration_seconds'], plan['recorded_times'])
    start = time.monotonic(); traces, checks = {}, {}
    for condition in plan['conditions']:
        name = condition['name']; print('Integrating registered phosphate ledger:', name, flush=True)
        trace = simulate_phosphate_ledger(source, {key: condition['EGF_initial_nM'] if key == 'E' else 0 for key in LIGANDS},
            times, ledger, rtol=condition['rtol'])
        native_names = trace['species'][:-3]
        if len(native_names) != 1196 or trace['native_concentrations'].shape != (241, 1199):
            raise ValueError('The complete native1196+3observer schema is required')
        # Independent named-rate replay at retained native states. No quadrature
        # estimate of a gross integral is substituted for its integrated counter.
        rr = roadrunner.RoadRunner(source); rr_names = list(rr.model.getFloatingSpeciesIds())
        state_columns = [native_names.index(key) for key in rr_names]
        rr_reactions = list(rr.model.getReactionIds()); rx_columns = [rr_reactions.index(key) for key in ledger.reaction_ids]
        replayed, dormant = [], []
        for t, state in zip(times, trace['native_concentrations']):
            rr.model.setTime(float(t)); rr.model.setFloatingSpeciesConcentrations(state[state_columns])
            raw = np.asarray(rr.model.getReactionRates(), dtype=float)[rx_columns]
            replayed.append((ledger.coefficients@raw)*1e-9); dormant.append(float(raw[ledger.reaction_ids.index('vP75')]))
        replayed = np.asarray(replayed); rates = trace['phosphate_rate_mol_s']
        replay_error = float(np.max(abs(rates-replayed)/(1e-40+1e-12*np.maximum(abs(rates), abs(replayed)))))
        if replay_error > 1 or np.any(np.asarray(dormant) != 0): raise ValueError('Named native extent replay/dormant source failed')
        if not np.allclose(trace['native_concentrations'][:, -3:]*trace['volume_litre']*1e-9,
                trace['cumulative_phosphate_mol'], rtol=1e-13, atol=0): raise ValueError('Counter amount-coordinate map disagrees')
        with np.load(ROOT/LEGACY/(name+'.npz'), allow_pickle=False) as old:
            old_names = old['species'].tolist()
            if not np.array_equal(old['times'], times) or set(old_names[:-4]) != set(native_names): raise ValueError('Legacy native order/grid differs')
            legacy_values = old['concentrations'][:, [old_names.index(key) for key in native_names]]
        values = trace['native_concentrations'][:, :-3]
        state_error = float(np.max(abs(values-legacy_values)/(1e-6+.005*np.maximum(abs(values), abs(legacy_values)))))
        legacy_stock = legacy_values@ledger.inventory_coefficients(native_names); stock = trace['phosphate_inventory_mol']
        stock_error = float(np.max(abs(stock-legacy_stock)/(1e-26+1e-5*np.maximum(abs(stock), abs(legacy_stock)))))
        if max(state_error, stock_error) > 1: raise ValueError('Observation-only source differs from accepted legacy trajectory')
        np.savez_compressed(output/(name+'.npz'), times=times, species=np.asarray(trace['species']), counters=np.asarray(COUNTERS),
            concentrations=trace['native_concentrations'], cumulative_phosphate_mol=trace['cumulative_phosphate_mol'],
            phosphate_rate_mol_s=rates, phosphate_inventory_mol=stock, inventory_balance_error_mol=trace['inventory_balance_error_mol'])
        checks[name] = {'native_RHS_initial_and_nearby_bitwise_unchanged': trace['native_RHS_initial_and_nearby_bitwise_unchanged'],
            'instantaneous_identity_maximum_normalized_error': trace['instantaneous_inventory_identity_maximum_normalized_error'],
            'inventory_identity_maximum_normalized_error': trace['maximum_inventory_balance_normalized_error'],
            'maximum_inventory_identity_absolute_error_mol': float(np.max(abs(trace['inventory_balance_error_mol']))),
            'named_extent_replay_maximum_normalized_error': replay_error, 'dormant_vP75_literal_zero': True,
            'zero_initial_unformed_complex_maximum_absolute_nM': float(np.max(abs(values[:, native_names.index('ppERK_MKP3')]))),
            'legacy_all_native_state_maximum_normalized_error': state_error, 'legacy_stock_maximum_normalized_error': stock_error,
            'initial_and_final_inventory_mol': [float(stock[0]), float(stock[-1])],
            'final_gross_counter_mol': {key: float(amount) for key, amount in zip(COUNTERS, trace['cumulative_phosphate_mol'][-1])},
            'minimum_native_concentration_nM': float(np.min(values)), 'nfev': trace['nfev'], 'njev': trace['njev'], 'nlu': trace['nlu']}
        traces[name] = trace; print('Saved:', name, flush=True)
    numerical = convergence(traces['EGF_1nM'], traces['EGF_1nM_tight'])
    if numerical['maximum_normalized_error'] > 1: raise ValueError('Registered state/all-counter/stock convergence failed')
    verify(); artifacts = seal_artifacts(output)
    summary = {'protocol_sha256': protocol_sha, 'protocol': plan, 'conditions': checks,
        'standard_tight_convergence': numerical, 'artifact_sha256': artifacts, 'passed': True,
        'source_code_prior_outputs_unchanged': True, 'new_native_integrations': 3, 'new_LP_optimizations': 0,
        'energy_or_Pi_feedback_implemented': False, 'experimental_or_held_out_validation': False,
        'wall_seconds': time.monotonic()-start}
    payload = json.dumps(summary, indent=2, allow_nan=False)+'\n'
    if sum(path.stat().st_size for path in output.iterdir())+len(payload.encode()) > plan['maximum_output_bytes']:
        raise RuntimeError('Registered retained-output budget exceeded')
    disk_guard(len(payload.encode())); (output/'summary.json').write_text(payload)
    print(json.dumps({'passed': True, 'output': str(output), 'wall_seconds': summary['wall_seconds']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__); commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare'); prepare.add_argument('--output', type=Path, required=True)
    execute = commands.add_parser('run'); execute.add_argument('--protocol', type=Path, required=True)
    execute.add_argument('--protocol-sha', required=True); execute.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT: raise ValueError('Run from the project root')
    if args.command == 'prepare':
        plan = prepare_protocol()
        with (ROOT/relative(args.output)).open('x') as handle: handle.write(json.dumps(plan, indent=2)+'\n')
        print(json.dumps({'protocol': str(args.output), 'sha256': digest(args.output), 'new_native_engine_or_ODE_runs': 0}))
    else: run(args.protocol, args.protocol_sha, args.output)


if __name__ == '__main__': main()
