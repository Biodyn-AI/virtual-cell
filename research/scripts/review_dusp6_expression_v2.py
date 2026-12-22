#!/usr/bin/env python3
"""Independently replay retained DUSP6 expression evidence without integration."""

from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import libsbml
import numpy as np
import roadrunner

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/dusp6_expression_v2'
EVENTS = [('PTEN_RNA', 'vTC102', 'm_PTEN'),
          ('PTEN_protein', 'vTL102', 'PTEN'),
          ('DUSP6_RNA', 'vTC92', 'm_DUSP6'),
          ('DUSP6_protein', 'vTL92', 'MKP3')]
NATIVE = 'b06c0bf5b36af735607a6841de0bd7cfd7a9767380d0d6fed31f33aa2ef8ef6c'
PLAN = '1e85dc04c93d2c5b6a660a55123143c17bec6ef8e9479de9343edaed42ba6e43'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized_error(left, right, absolute, relative):
    left, right = np.asarray(left), np.asarray(right)
    assert left.shape == right.shape and np.all(np.isfinite(left)) and np.all(np.isfinite(right))
    return float(np.max(np.abs(left-right)/(absolute+relative*np.maximum(np.abs(left), np.abs(right)))))


def main():
    summary_path = RUN/'summary.json'
    summary = json.loads(summary_path.read_text())
    assert summary['passed'] and summary['source_reference_code_candidate_unchanged']
    assert summary['plan_sha256'] == PLAN
    snapshots = {str(summary_path): digest(summary_path), str(Path(__file__)): digest(__file__)}
    for path, expected in summary['source_and_code_sha256'].items():
        actual = ROOT/path
        assert digest(actual) == expected, path
        snapshots[str(actual)] = expected
    for name, expected in summary['artifact_sha256'].items():
        actual = RUN/name
        assert digest(actual) == expected, name
        snapshots[str(actual)] = expected
    native_path = ROOT/summary['protocol']['native_model_path']
    assert digest(native_path) == NATIVE
    native = libsbml.readSBMLFromFile(str(native_path))
    model = native.getModel()
    volume = model.getCompartment('Cytoplasm').getSize()
    factor = volume*1e-9
    value = lambda name: model.getParameter(name).getValue()
    initial = lambda name: model.getSpecies(name).getInitialConcentration()
    candidate_path = RUN/'SPARCED_DUSP6_induced_component_off.xml'
    candidate = libsbml.readSBMLFromFile(str(candidate_path))
    assert candidate.getModel().getParameter('k2812_2').getValue() == 0
    candidate.getModel().getParameter('k2812_2').setValue(value('k2812_2'))
    assert libsbml.writeSBMLToString(candidate) == libsbml.writeSBMLToString(native)
    assert not model.getNumRules() and not model.getNumEvents() and not model.getNumInitialAssignments()
    # Derive global parameter ownership independently of the runner helper.
    def names(node):
        return ({node.getName()} if node.isName() else set()).union(
            *(names(node.getChild(i)) for i in range(node.getNumChildren())))
    owners = []
    for reaction in model.getListOfReactions():
        law = reaction.getKineticLaw()
        assert not any(p.getId() in {'k2812_1', 'k2812_2'} for p in
                       [*law.getListOfLocalParameters(), *law.getListOfParameters()])
        if 'k2812_2' in names(law.getMath()): owners.append(reaction.getId())
    assert owners == ['vTC92']

    def closed_rna(times, gene, basal, on, off, decay):
        # Solve the native concentration-clock AG pair analytically, then its
        # linear RNA equation and cumulative gross transcription amount.
        active = initial('ag_'+gene)
        total = active+initial('ig_'+gene)
        relaxation = (value(on)+value(off))/volume
        equilibrium = total*value(on)/(value(on)+value(off))
        transient = active-equilibrium
        d, b = value(decay), value(basal)
        survival = np.exp(-d*times)
        rna = (initial('m_'+gene)*survival+b*equilibrium*(-np.expm1(-d*times))/d
               +b*transient*(survival-np.exp(-relaxation*times))/(relaxation-d))
        cumulative = factor*b*(equilibrium*times+transient*(-np.expm1(-relaxation*times))/relaxation)
        return rna, cumulative

    pool_path = ROOT/'results/dusp6_pool_audit_v1.json'
    pool_report = json.loads(pool_path.read_text())
    assert pool_report['passed']
    snapshots[str(pool_path)] = digest(pool_path)
    for path, expected in pool_report['input_and_code_sha256'].items():
        assert digest(path) == expected
        snapshots[path] = expected
    low, high = pool_report['source']['protein_decay_comparison_interval_s_inverse']
    free_exact = (Fraction.from_float(value('k221'))
                  *Fraction.from_float(model.getCompartment('Nucleus').getSize())
                  /Fraction.from_float(volume))
    exact_losses = [free_exact, Fraction.from_float(value('k2425')), Fraction.from_float(value('k2426'))]
    assert Fraction.from_float(low) <= min(exact_losses)
    assert Fraction.from_float(high) >= max(exact_losses)

    traces, checks = {}, {}
    for condition in summary['protocol']['conditions']:
        name = condition['name']
        with np.load(RUN/(name+'.npz'), allow_pickle=False) as stored:
            trace = {key: stored[key].copy() for key in stored.files}
        traces[name] = trace
        times, states = trace['times'], trace['concentrations']
        species = trace['species'].tolist()
        assert len(species) == 1200 and len(set(species)) == 1200
        assert np.array_equal(times, np.linspace(0, 86400, 241))
        assert list(zip(trace['event_names'], trace['event_reactions'], trace['event_products'])) == EVENTS
        assert states.shape == (241, 1200) and np.all(np.isfinite(states))
        assert np.min(states[:, :1196]) >= -1e-9
        rates, births = trace['birth_rate_mol_s'], trace['cumulative_birth_mol']
        assert rates.shape == births.shape == (241, 4)
        assert np.all(np.isfinite(rates)) and np.all(rates >= 0)
        assert np.all(np.isfinite(births)) and np.all(births[0] == 0)
        assert np.min(np.diff(births, axis=0)) >= -1e-28
        columns = lambda key: states[:, species.index(key)]
        counters = np.stack([columns('cumulative_'+event[0]+'_birth_reference') for event in EVENTS], axis=1)*factor
        assert np.allclose(counters, births, rtol=1e-13, atol=0)
        # Evaluate explicit source expressions independently of the observer's
        # named-rate extraction; no model is integrated here.
        beta = 0 if condition['model'] == 'induced_off' else value('k2812_2')
        x, y = (columns('ppERKnuc')/40)**4, (columns('pRSKnuc')/10)**4
        gate = columns('EIF4E')
        explicit = factor*np.stack([
            value('k2822_1')*columns('ag_PTEN'),
            value('k104_1')*columns('m_PTEN')*gate/(value('k104_2')+gate),
            (value('k2812_1')+beta*(x+y)/(1+x+y))*columns('ag_DUSP6'),
            value('k94_1')*columns('m_DUSP6')*gate/(value('k94_2')+gate)], axis=1)
        rr = roadrunner.RoadRunner(str(candidate_path if beta == 0 else native_path))
        order = [species.index(key) for key in rr.model.getFloatingSpeciesIds()]
        reaction_ids = list(rr.model.getReactionIds())
        rate_columns = [reaction_ids.index(event[1]) for event in EVENTS]
        replay = []
        for time, state in zip(times, states):
            rr.model.setTime(float(time))
            rr.model.setFloatingSpeciesConcentrations(state[order])
            replay.append(np.asarray(rr.model.getReactionRates())[rate_columns]*1e-9)
        selected = {'explicit_source_rate_error': normalized_error(rates, explicit, 1e-40, 1e-12),
                    'independent_RoadRunner_rate_error': normalized_error(rates, replay, 1e-40, 1e-12)}
        genes = [('PTEN', 'k2822_1', 'k2540', 'k2681', 'k2963', 0)]
        if beta == 0: genes.append(('DUSP6', 'k2812_1', 'k2530', 'k2671', 'k2953', 2))
        for gene, basal, on, off, decay, event in genes:
            rna, gross = closed_rna(times, gene, basal, on, off, decay)
            selected[gene+'_analytic_RNA_error'] = normalized_error(columns('m_'+gene), rna, 1e-12, 1e-6)
            selected[gene+'_analytic_birth_error'] = normalized_error(births[:, event], gross, 1e-26, 1e-6)
        # Independent nonrecursive extremal-kernel calculation; this does not
        # call the production audit's recurrence or assume equal protein loss.
        protein_forms = states[:, [species.index(key) for key in ['MKP3', 'pERK_MKP3', 'ppERK_MKP3']]]
        assert np.all(protein_forms >= 0)
        protein = protein_forms.sum(axis=1)*factor
        lower, upper = [protein[0]], [protein[0]]
        for index in range(1, len(times)):
            increments = np.diff(births[:index+1, 3])
            lower.append(protein[0]*np.exp(-high*times[index])+np.dot(
                increments, np.exp(-high*(times[index]-times[:index]))))
            upper.append(protein[0]*np.exp(-low*times[index])+np.dot(
                increments, np.exp(-low*(times[index]-times[1:index+1]))))
        scale = 1e-26+1e-6*np.maximum.reduce([protein, np.full_like(protein, protein[0]), births[:, 3]])
        selected['independent_pool_kernel_violation'] = float(np.max(np.maximum.reduce([
            np.asarray(lower)-protein, protein-np.asarray(upper), np.zeros_like(protein)])/scale))
        assert all(value <= 1 for value in selected.values()), (name, selected)
        checks[name] = selected

    standard, tight = traces['EGF_1nM'], traces['EGF_1nM_tight']
    assert np.array_equal(standard['species'], tight['species'])
    state_error = normalized_error(standard['concentrations'][:, :1196], tight['concentrations'][:, :1196], 1e-6, .005)
    counter_error = normalized_error(standard['cumulative_birth_mol'], tight['cumulative_birth_mol'], 1e-26, 1e-5)
    assert max(state_error, counter_error) <= 1
    legacy_checks = {}
    for name in ['no_EGF', 'EGF_1nM', 'EGF_1nM_tight']:
        current = traces[name]
        with np.load(ROOT/'runs/pten_coupling_v2'/(name+'.npz'), allow_pickle=False) as previous:
            assert np.array_equal(current['times'], previous['times'])
            old_names = previous['species'].tolist()
            indices = [old_names.index(key) for key in current['species'][:1196]]
            errors = [normalized_error(current['concentrations'][:, :1196], previous['concentrations'][:, indices], 1e-6, .005),
                      normalized_error(current['cumulative_birth_mol'][:, 1], previous['cumulative_birth_mol'], 1e-26, 1e-5)]
            assert max(errors) <= 1
            legacy_checks[name] = errors
    assert all(digest(path) == expected for path, expected in snapshots.items())
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
              'conditions': checks, 'state_convergence_error': state_error,
              'counter_convergence_error': counter_error, 'legacy_state_and_PTEN_counter_errors': legacy_checks,
              'candidate_only_global_k2812_2_zeroed': True, 'basal_coefficient_preserved': value('k2812_1'),
              'pool_review': 'Complete source stoichiometry, nonnegative individual forms, free k221*Vn/Vc and bound k2425/k2426 support fast/slow comparison, not a single common decay constant.',
              'input_sha256': snapshots, 'new_ODE_integrations': 0, 'new_LP_optimizations': 0,
              'experimental_validation': False, 'source_or_retained_artifact_edits': False}
    output = ROOT/'results/dusp6_expression_v2_independent_review.json'
    with output.open('x') as handle: handle.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'passed': True, 'output': str(output), 'sha256': digest(output)}))


if __name__ == '__main__': main()
