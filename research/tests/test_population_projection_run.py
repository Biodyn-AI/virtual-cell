"""Derivative-only driver checks the actual amount/concentration APIs."""

from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import roadrunner

import vhcell.population_projection as population
from vhcell.population_projection import project_population

ROOT = Path(population.__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('population_driver', ROOT/'scripts/validate_population_projection.py')
driver = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(driver)
FIXTURE_SPEC = importlib.util.spec_from_file_location('population_fixture', ROOT/'tests/test_population_projection.py')
fixture = importlib.util.module_from_spec(FIXTURE_SPEC)
FIXTURE_SPEC.loader.exec_module(fixture)


def controls(source):
    profiles = []
    for name, cells, volume in [('source_density_N1', 1, 8), ('equal_density_N2', 2, 16), ('double_density_N2', 2, 8)]:
        _, context = project_population(source, cells=cells, medium_volume_litre=volume)
        profiles.append({'name': name, 'context': context,
            'expected_external_RHS_relative_scale': 8/(volume/cells),
            'expected_nonexternal_RHS_relative_scale': 1,
            'expected_reaction_extent_relative_scale': 1,
            'expected_allocated_external_amount_relative_scale': (volume/cells)/8,
            'expected_true_well_external_amount_relative_scale': volume/8})
    return profiles


def test_direct_roadrunner_api_uses_concentration_rates_and_amount_rates_separately():
    source = fixture.xml(fixture.fixture())
    species, reactions, _, _, _ = driver.source_layout(source)
    snapshot = driver.capture(roadrunner.RoadRunner(source), species, reactions, {'E': 3, 'R': 4, 'C': 1}, 2)
    order = {name: index for index, name in enumerate(species)}
    assert snapshot['reaction_rates'][reactions.index('bind')] == 12
    assert snapshot['reaction_rates'][reactions.index('release')] == pytest.approx(.4)
    assert snapshot['concentration_rates'][order['E']] == pytest.approx(-11.6/8)
    assert snapshot['amount_rates'][order['E']] == pytest.approx(-11.6)
    assert snapshot['amounts'][order['E']] == 24
    assert snapshot['concentration_rates'][order['C']] == pytest.approx(11.6/2)
    assert snapshot['amount_rates'][order['C']] == pytest.approx(11.6)


def test_all_three_contexts_keep_fixed_state_and_check_true_well_balance_without_simulation(monkeypatch):
    source = fixture.xml(fixture.fixture())
    monkeypatch.setattr(roadrunner.RoadRunner, 'simulate', lambda *args: pytest.fail('Trajectory integration is forbidden'))
    checked = driver.evaluate_controls(source, controls(source), {'E': 3, 'R': 4, 'C': 1}, 2, native_profile=False)
    assert checked['passed'] and checked['unique_models_built'] == 2
    assert checked['native_dimensions'] == {'species': 3, 'reactions': 2, 'external': 1, 'nonexternal': 2}
    assert len(checked['controls']) == 3
    for item in checked['controls'].values():
        assert max(item['maximum_normalized_errors'].values()) <= 1
        assert item['identical_actual_fixed_concentrations']
        assert item['bitwise_equal_nonexternal_concentration_RHS']
    assert checked['controls']['double_density_N2']['context']['source_relative_extracellular_RHS_scale'] == 2
    assert checked['new_ODE_integrations'] == checked['new_LP_optimizations'] == 0


@pytest.mark.parametrize('field, species_id', [
    ('concentration_rates', 'R'), ('concentration_rates', 'E'),
    ('amount_rates', 'E'), ('amounts', 'E'), ('reaction_rates', None),
])
def test_changed_cell_rate_external_scale_amount_or_extent_is_detected(field, species_id):
    source = fixture.xml(fixture.fixture())
    profiles = controls(source)
    species, reactions, external, volumes, matrix = driver.source_layout(source)
    reference = driver.capture(roadrunner.RoadRunner(source), species, reactions, {'E': 3, 'R': 4, 'C': 1}, 0)
    candidate_source, _ = project_population(source, cells=2, medium_volume_litre=8)
    candidate = driver.capture(roadrunner.RoadRunner(candidate_source), species, reactions, {'E': 3, 'R': 4, 'C': 1}, 0)
    index = 0 if species_id is None else species.index(species_id)
    candidate[field][index] += 1
    with pytest.raises(ValueError):
        driver.check_control(reference, candidate, profiles[2], species, external, volumes, matrix)


def test_common_actual_concentration_mismatch_is_rejected():
    source = fixture.xml(fixture.fixture())
    species, reactions, external, volumes, matrix = driver.source_layout(source)
    reference = driver.capture(roadrunner.RoadRunner(source), species, reactions, {'E': 3, 'R': 4, 'C': 1}, 0)
    changed = deepcopy(reference); changed['concentrations'][0] += 1e-8
    with pytest.raises(ValueError, match='concentration'):
        driver.check_control(reference, changed, controls(source)[0], species, external, volumes, matrix)


def test_balance_tolerance_scales_by_opposing_reaction_terms():
    # A zero net exchange can arise from large opposing flows. Comparing
    # against only the zero net would reject ordinary cancellation roundoff.
    terms = np.array([[1., -1.]])*1e-10
    assert driver.balance_error(np.array([1e-25]), terms) < 1
    assert driver.balance_error(np.array([1e-20]), terms) > 1


def test_invalid_metadata_is_rejected_before_any_engine_construction(monkeypatch):
    source = fixture.xml(fixture.fixture()); profiles = controls(source)
    profiles[2]['context']['candidate_sha256'] = 'unreviewed'
    monkeypatch.setattr(roadrunner, 'RoadRunner', lambda *args: pytest.fail('Invalid metadata reached an engine'))
    with pytest.raises(ValueError):
        driver.evaluate_controls(source, profiles, {'E': 3, 'R': 4, 'C': 1}, 0, native_profile=False)


def test_source_profile_cannot_be_replaced_with_a_generic_model(monkeypatch):
    source = fixture.xml(fixture.fixture())
    monkeypatch.setattr(roadrunner, 'RoadRunner', lambda *args: pytest.fail('Unpinned native model reached an engine'))
    with pytest.raises(ValueError, match='native'):
        driver.evaluate_controls(source, controls(source), {'E': 3, 'R': 4, 'C': 1}, 0, native_profile=True)


@pytest.mark.parametrize('bad', [np.array([np.nan, 0, 0]), np.array([1, 2])])
def test_nonfinite_or_missized_engine_output_is_rejected(bad):
    source = fixture.xml(fixture.fixture())
    species, reactions, external, volumes, matrix = driver.source_layout(source)
    snapshot = driver.capture(roadrunner.RoadRunner(source), species, reactions, {'E': 3, 'R': 4, 'C': 1}, 0)
    changed = deepcopy(snapshot); changed['amount_rates'] = bad
    with pytest.raises(ValueError, match='Finite correctly sized'):
        driver.check_control(snapshot, changed, controls(source)[0], species, external, volumes, matrix)


def registered_plan():
    import json
    base = json.loads((ROOT/driver.BASE).read_text())
    plan = deepcopy(base)
    plan['schema_version'] = 2
    plan['registered_utc'] = 'registration-only change'
    plan['input_sha256'].update({name: 'new pin' for name in [driver.BASE, driver.REVIEW, driver.DRIVER, driver.TESTS]})
    plan['driver_registration'] = {'driver': driver.DRIVER, 'tests': driver.TESTS, 'parent_protocol': driver.BASE}
    return plan, base


def test_registration_preserves_parent_physics_and_complete_input_pins():
    plan, base = registered_plan()
    driver.validate_registration(plan, base)
    assert plan['fixed_concentration_input'] == base['fixed_concentration_input']


@pytest.mark.parametrize('change', ['state', 'criterion', 'context', 'pin', 'missing_driver'])
def test_registration_rejects_unapproved_physics_criteria_or_pin_changes(change):
    plan, base = registered_plan()
    if change == 'state': plan['fixed_concentration_input']['ligand_initial_override_nM']['E'] = 2
    if change == 'criterion': plan['floating_acceptance']['external_balance_error_mol_s'] = 'weakened'
    if change == 'context': plan['controls'][2]['context']['cells'] = 3
    if change == 'pin': plan['input_sha256'][base['source']] = 'replacement source'
    if change == 'missing_driver': plan['input_sha256'].pop(driver.DRIVER)
    with pytest.raises(ValueError): driver.validate_registration(plan, base)
