#!/usr/bin/env python3
"""Run the registered upstream perturbation of the PTEN resource boundary."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import libsbml
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from vhcell.expression_amounts import AVOGADRO_SI
from vhcell.pip3_intervention import ablate_pip3_generation
from vhcell.signaling import LIGANDS
from vhcell.signaling_demand import simulate_birth_amounts

PLAN_SHA = 'ffaea614321f4fd900bed55c613d2f886addb4f2be451fcfcd5eb8559e6dce5d'


def digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    if shutil.disk_usage('.').free < 1_100_000_000:
        raise RuntimeError('Preserve the shared free-disk buffer')
    args.output.mkdir(parents=True, exist_ok=False)
    plan_path = Path('models/pip3_coupling_control_protocol_v1.json')
    if digest(plan_path) != PLAN_SHA:
        raise ValueError('The registered intervention plan changed')
    plan = json.loads(plan_path.read_text())
    inputs = {'native_sbml': Path('data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'),
              'base_coupling_summary': Path('runs/pten_coupling_v2/summary.json'),
              'base_coupling_manifest': Path('runs/pten_coupling_v2/manifest.json')}
    hashes = {name: digest(path) for name, path in inputs.items()}
    if any(hashes[name] != plan[name + '_sha256'] for name in inputs):
        raise ValueError('A pinned source or baseline differs')
    code = [Path(__file__), *[Path('src/vhcell') / (name + '.py') for name in
            ['pip3_intervention', 'signaling_demand', 'expression_amounts', 'signaling_sparse', 'signaling']],
            Path('scripts/run_python.py'), Path('requirements.lock.txt')]
    code_hashes = {str(path): digest(path) for path in code}
    baseline = json.loads(inputs['base_coupling_summary'].read_text())
    if not baseline['passed_chemical_numerical_coupling_checks'] or not baseline['source_files_unchanged']:
        raise ValueError('The inherited resource certificate did not pass')
    native = inputs['native_sbml'].read_text()
    candidate, intervention = ablate_pip3_generation(native)
    if intervention['candidate_sha256'] != plan['candidate_sbml_sha256']:
        raise ValueError('The candidate does not match the registered transformation')
    # The analytic PTEN-demand bound depends on these closed reaction blocks.
    # Prove they are identical before reusing the baseline's resource certificate.
    before, after = [libsbml.readSBMLFromString(text) for text in [native, candidate]]
    for rid in ['vGac102', 'vGin102', 'vTC102', 'vTCd102', 'vTL102']:
        if before.getModel().getReaction(rid).toSBML() != after.getModel().getReaction(rid).toSBML():
            raise ValueError('The inherited PTEN-bound reaction differs: ' + rid)
    (args.output / 'candidate.xml').write_text(candidate)
    manifest = {'plan_sha256': PLAN_SHA, 'input_sha256': hashes, 'code_sha256': code_hashes,
                'candidate_sha256': intervention['candidate_sha256']}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    traces, summaries = {}, {}
    times = np.linspace(0, plan['duration_seconds'], plan['recorded_times'])
    bound = baseline['continuous_physical_domain_birth_bound_mol_s']
    for condition in plan['conditions']:
        name = condition['name']
        print('Integrating upstream intervention:', name, flush=True)
        trace = simulate_birth_amounts(candidate, {key: 1 if key == 'E' else 0 for key in LIGANDS},
                                       times, birth_mode=condition['birth_mode'], rtol=condition['rtol'])
        if (np.max(trace['birth_rate_mol_s']) > bound * (1 + 1e-12)
                or np.max(trace['cumulative_birth_mol'] - bound * times) > 1e-26):
            raise ValueError('The sampled intervention violates the inherited demand bound')
        np.savez_compressed(args.output / (name + '.npz'), times=times, species=np.asarray(trace['species']),
            concentrations=trace['native_concentrations'], cumulative_birth_mol=trace['cumulative_birth_mol'],
            birth_rate_mol_s=trace['birth_rate_mol_s'])
        traces[name] = trace
        amount = float(trace['cumulative_birth_mol'][-1])
        summaries[name] = {'integrated_birth_mol': amount, 'integrated_SI_event_equivalents': amount * AVOGADRO_SI,
            'minimum_birth_mol_s': float(min(trace['birth_rate_mol_s'])),
            'maximum_birth_mol_s': float(max(trace['birth_rate_mol_s'])),
            'selected_traces_nM': {key: trace['native_concentrations'][:, trace['species'].index(key)].tolist()
                                  for key in ['PIP3', 'EIF4E', 'm_PTEN', 'PTEN', 'PIP3_PTEN']}}
    standard, tight = [traces[key] for key in ['PIP3_generation_off', 'PIP3_generation_off_tight']]
    acceptance = plan['numerical_acceptance']
    error = abs(standard['native_concentrations'][:, :-1] - tight['native_concentrations'][:, :-1])
    scale = acceptance['all_states_absolute_nM'] + acceptance['all_states_relative'] * np.maximum(
            abs(standard['native_concentrations'][:, :-1]), abs(tight['native_concentrations'][:, :-1]))
    amount_error = abs(standard['cumulative_birth_mol'] - tight['cumulative_birth_mol'])
    amount_scale = acceptance['counter_absolute_mol'] + acceptance['counter_relative'] * np.maximum(
            abs(standard['cumulative_birth_mol']), abs(tight['cumulative_birth_mol']))
    numerical = {'all_state_maximum_normalized_error': float(np.max(error / scale)),
                 'cumulative_maximum_normalized_error': float(np.max(amount_error / amount_scale))}
    fixed_amount = summaries['PIP3_generation_off_fixed_birth_gate']['integrated_birth_mol']
    baseline_fixed = baseline['expression']['EGF_fixed_birth_gate']['integrated_birth_mol']
    numerical['fixed_gate_integral_normalized_difference'] = abs(fixed_amount - baseline_fixed) / (
            acceptance['counter_absolute_mol'] + acceptance['counter_relative'] * max(fixed_amount, baseline_fixed))
    if max(numerical.values()) > 1:
        raise ValueError('Registered convergence or fixed-gate accounting control failed')
    amount = summaries['PIP3_generation_off']['integrated_birth_mol']
    baseline_amount = baseline['expression']['EGF_1nM']['integrated_birth_mol']
    costs = {}
    for isoform in baseline['protocol']['isoforms']:
        length = isoform['length']
        costs[isoform['reference_id']] = {'gross_AA_mol': {aa: count * amount for aa, count in isoform['amino_acid_counts'].items()},
            'charging_ATP_to_AMP_mol': length * amount, 'elongation_GTP_to_GDP_mol': 2 * (length - 1) * amount}
    if any(digest(path) != hashes[name] for name, path in inputs.items()) or any(
            digest(path) != sha for path, sha in code_hashes.items()):
        raise ValueError('Inputs or implementation changed during execution')
    if sum(path.stat().st_size for path in args.output.rglob('*') if path.is_file()) > 20 * 1024**2:
        raise RuntimeError('Intervention output exceeds its 20MiB retained budget')
    report = {'protocol': plan, 'manifest': manifest, 'intervention': intervention, 'expression': summaries,
        'numerical_controls': numerical, 'native_birth_fraction_of_base_EGF': amount / baseline_amount,
        'gross_costs_mol_per_cell_over_24h': costs, 'inherited_continuous_bound_mol_s': bound,
        'resource_admission_scope': 'Same conditional supply operator and unchanged closed PTEN bound; all declared sequence-cost mixtures inherit baseline feasibility, conditional on finite physical EIF4E>=0.',
        'source_files_unchanged': True, 'passed_in_model_mechanistic_checks': True,
        'independent_experimental_validation': False, 'wall_seconds': time.monotonic() - started}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'passed': True, 'native_birth_fraction_of_base_EGF': amount / baseline_amount,
                      'wall_seconds': report['wall_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
