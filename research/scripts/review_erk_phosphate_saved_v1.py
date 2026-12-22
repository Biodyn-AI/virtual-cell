#!/usr/bin/env python3
"""Independent XML/rate replay of retained ERK ledgers; no integration or LP."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import roadrunner

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/erk_phosphate_v1'
NATIVE = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
PLAN = 'f7480ca9c36544c00eb2c3af7391b7c6e7ca2e85a7588d42d0ccb389920dc8ed'
COUNTERS = ['ERK_phosphate_addition', 'ERK_dephosphorylation_release_equivalent', 'ERK_phosphoprotein_loss']
CONDITIONS = ['no_EGF', 'EGF_1nM', 'EGF_1nM_tight']


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def error(left, right, absolute, relative):
    left, right = np.asarray(left), np.asarray(right)
    assert left.shape == right.shape and np.all(np.isfinite(left)) and np.all(np.isfinite(right))
    return float(np.max(np.abs(left-right)/(absolute+relative*np.maximum(np.abs(left), np.abs(right)))))


def main():
    summary = load(RUN/'summary.json')
    plan = summary['protocol']
    assert summary['passed'] is True and summary['source_code_prior_outputs_unchanged'] is True
    assert summary['protocol_sha256'] == PLAN
    assert digest(ROOT/'models/erk_phosphate_protocol_v1.json') == PLAN
    assert plan == load(ROOT/'models/erk_phosphate_protocol_v1.json')
    snapshots = {str(RUN/'summary.json'): digest(RUN/'summary.json'), str(Path(__file__)): digest(__file__),
                 str(ROOT/'models/erk_phosphate_protocol_v1.json'): PLAN}
    assert len(plan['input_sha256']) == 41
    for name, expected in plan['input_sha256'].items():
        assert digest(ROOT/name) == expected, name
        snapshots[str(ROOT/name)] = expected
    assert set(summary['artifact_sha256']) == {'manifest.json', *[name+'.npz' for name in CONDITIONS]}
    for name, expected in summary['artifact_sha256'].items():
        assert digest(RUN/name) == expected, name
        snapshots[str(RUN/name)] = expected
    manifest = load(RUN/'manifest.json')
    assert manifest == {'protocol_sha256': PLAN, 'protocol': plan}

    native_path = ROOT/plan['source']
    assert digest(native_path) == NATIVE
    audit = load(ROOT/plan['audit'])
    partition = load(ROOT/plan['independent_partition_review'])
    assert digest(ROOT/plan['audit']) == 'cc5fb85ad9ddb46c06c35161d9778ca953d98a6889799654e7033fa6e26315c4'
    assert digest(ROOT/plan['independent_partition_review']) == 'aa561843a92c100f10210edf94cb21d625ee57aba0003bbeed0233ea13a36e13'
    # Reconstruct incidence directly from XML, without the observer or its
    # builder. Each activation weight is separately source-audited meaning.
    xml = ET.parse(native_path).getroot()
    namespace = {'s': xml.tag.split('}')[0][1:]}
    model = xml.find('s:model', namespace)
    volumes = {item.attrib['id']: float(item.attrib['size']) for item in model.findall('s:listOfCompartments/s:compartment', namespace)}
    species = {item.attrib['id']: item.attrib for item in model.findall('s:listOfSpecies/s:species', namespace)}
    weights = {name: record['activation_phosphate_ledger_weight'] for name, record in audit['source_erk_species'].items()}
    assert len(weights) == 22 and set(weights) == {name for name in species if 'ERK' in name}
    local_scales = {name: volumes[species[name]['compartment']]*1e-9 for name in weights}
    loss_ids = set(audit['complete_formal_inventory']['death_or_sink_reactions'])
    maps = [{}, {}, {}]
    incident = {}
    for reaction in model.findall('s:listOfReactions/s:reaction', namespace):
        delta_n = delta_p = 0.
        touched = False
        for side, sign in [('listOfReactants', -1), ('listOfProducts', 1)]:
            for ref in reaction.findall('s:'+side+'/s:speciesReference', namespace):
                name = ref.attrib['species']
                if name in weights:
                    touched = True
                    delta_n += sign*float(ref.attrib.get('stoichiometry', 1))
                    delta_p += sign*float(ref.attrib.get('stoichiometry', 1))*weights[name]
        if touched: incident[reaction.attrib['id']] = [delta_n, delta_p]
        if delta_p:
            owner = 0 if delta_p > 0 else 2 if reaction.attrib['id'] in loss_ids else 1
            maps[owner][reaction.attrib['id']] = abs(delta_p)
    assert len(incident) == 82
    assert maps == [partition['counter_reaction_coefficients'][name] for name in ['addition', 'dephosphorylation_release', 'phosphoprotein_loss']]
    assert maps == plan['counter_coefficients']
    for record in audit['all_ERK_incident_reactions']:
        assert incident[record['id']] == [record['ERK_moiety_delta'], record['ERK_activation_phosphate_ledger_delta']]

    rr = roadrunner.RoadRunner(str(native_path))
    native_names = list(rr.model.getFloatingSpeciesIds())
    reaction_names = list(rr.model.getReactionIds())
    assert len(native_names) == 1196 and len(reaction_names) == 2998
    coefficient_matrix = np.array([[mapping.get(name, 0) for name in reaction_names] for mapping in maps])
    rr_inventory = np.array([weights.get(name, 0)*local_scales.get(name, 0) for name in native_names])
    expected_times = np.linspace(0, 86400, 241)
    traces, checks = {}, {}
    for name in CONDITIONS:
        with np.load(RUN/(name+'.npz'), allow_pickle=False) as archive:
            stored = {key: archive[key].copy() for key in archive.files}
        names = stored['species'].tolist()
        states, gross, rates = stored['concentrations'], stored['cumulative_phosphate_mol'], stored['phosphate_rate_mol_s']
        assert stored['counters'].tolist() == COUNTERS
        assert len(set(names)) == len(names) == 1199 and set(names[:-3]) == set(native_names)
        assert states.shape == (241, 1199) and gross.shape == rates.shape == (241, 3)
        assert np.array_equal(stored['times'], expected_times) and np.all(np.isfinite(states))
        assert np.min(states[:, :-3]) >= -1e-9
        assert np.all(np.isfinite(gross)) and np.all(gross[0] == 0) and np.min(np.diff(gross, axis=0)) >= -1e-28
        assert np.all(np.isfinite(rates)) and np.all(rates >= 0)
        counter_columns = [names.index('cumulative_'+counter+'_reference') for counter in COUNTERS]
        assert np.allclose(states[:, counter_columns]*volumes['Cytoplasm']*1e-9, gross, rtol=1e-13, atol=0)
        stock = np.zeros(len(expected_times))
        for key, weight in weights.items(): stock += states[:, names.index(key)]*weight*local_scales[key]
        stock_error = error(stock, stored['phosphate_inventory_mol'], 1e-32, 1e-13)
        balance = stock-stock[0]-gross[:, 0]+gross[:, 1]+gross[:, 2]
        scale = 1e-26+1e-8*np.maximum.reduce([np.full_like(stock, abs(stock[0])), abs(stock), np.sum(abs(gross), axis=1)])
        inventory_error = float(np.max(abs(balance)/scale))
        state_columns = [names.index(key) for key in native_names]
        replay, instantaneous = [], []
        for time, state in zip(expected_times, states):
            rr.model.setTime(float(time))
            rr.model.setFloatingSpeciesConcentrations(state[state_columns])
            raw = np.asarray(rr.model.getReactionRates())
            replay.append(coefficient_matrix@raw*1e-9)
            terms = rr_inventory*np.asarray(rr.model.getFloatingSpeciesConcentrationRates())
            activity = max(np.sum(abs(terms)), np.sum(abs(replay[-1])))
            instantaneous.append(abs(np.sum(terms)-replay[-1]@[1, -1, -1])/(1e-30+1e-12*activity))
            assert raw[reaction_names.index('vP75')] == 0
        rate_error = error(rates, replay, 1e-40, 1e-12)
        with np.load(ROOT/plan['legacy_run']/(name+'.npz'), allow_pickle=False) as previous:
            old_names = previous['species'].tolist()
            assert np.array_equal(previous['times'], expected_times) and set(old_names[:-4]) == set(native_names)
            old_native = previous['concentrations'][:, [old_names.index(key) for key in names[:-3]]]
            legacy_error = error(states[:, :-3], old_native, 1e-6, .005)
            old_stock = sum(previous['concentrations'][:, old_names.index(key)]*weight*local_scales[key] for key, weight in weights.items())
            legacy_stock_error = error(stock, old_stock, 1e-26, 1e-5)
        unformed = float(np.max(abs(states[:, names.index('ppERK_MKP3')])))
        assert unformed == 0
        selected = {'stock_reconstruction_error': stock_error, 'inventory_integral_identity_error': inventory_error,
                    'named_rate_replay_error': rate_error, 'all_retained_states_instantaneous_identity_error': float(max(instantaneous)),
                    'legacy_all1196_state_error': legacy_error, 'legacy_stock_error': legacy_stock_error}
        assert max(selected.values()) <= 1, (name, selected)
        selected.update({'unformed_ppERK_MKP3_maximum_abs_nM': unformed,
                         'dormant_vP75_literal_zero_all241_times': True,
                         'final_gross_counter_mol': gross[-1].tolist(),
                         'initial_and_final_stock_mol': [float(stock[0]), float(stock[-1])]})
        checks[name], traces[name] = selected, stored

    a, b = traces['EGF_1nM'], traces['EGF_1nM_tight']
    assert np.array_equal(a['species'], b['species'])
    convergence = {'all1196_native_states': error(a['concentrations'][:, :-3], b['concentrations'][:, :-3], 1e-6, .005),
                   'all3_counters': error(a['cumulative_phosphate_mol'], b['cumulative_phosphate_mol'], 1e-26, 1e-5),
                   'stock': error(a['phosphate_inventory_mol'], b['phosphate_inventory_mol'], 1e-26, 1e-5)}
    assert max(convergence.values()) <= 1
    assert all(digest(path) == expected for path, expected in snapshots.items())
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
              'conditions': checks, 'independent_standard_tight_convergence': convergence,
              'partition_from_direct_XML_matches_audited_weights': True,
              'stock_uses_actual22_species_volumes': True,
              'input_sha256': snapshots, 'new_ODE_integrations': 0, 'new_LP_optimizations': 0,
              'source_or_retained_output_edits': False, 'experimental_validation': False,
              'scope': 'Exact source numerical phosphate-equivalent bookkeeping; no Pi pool, ATP feedback or complete chemical/physiological validation.'}
    output = ROOT/'results/erk_phosphate_saved_review_v1.json'
    with output.open('x') as handle: handle.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed': True, 'output': str(output), 'sha256': digest(output)}))


if __name__ == '__main__': main()
