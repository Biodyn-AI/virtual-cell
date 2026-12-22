"""Test the measured turnover scenarios while preserving native protein synthesis semantics."""
from pathlib import Path

import pytest

from vhcell.myc_protein_kinetics import apply_myc_protein_kinetics_sbml, kinetic_scales

SOURCE = Path(__file__).resolve().parents[1] / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'


def test_preregistered_loss_and_translation_scales():
    assert kinetic_scales('current') == (1., 1.)
    assert kinetic_scales('turnover_only') == (.5, 1.)
    assert kinetic_scales('turnover_balanced') == (.5, .5)
    with pytest.raises(ValueError):
        kinetic_scales('fit')


@pytest.mark.parametrize('scenario, changed', [('turnover_only', {'k226'}), ('turnover_balanced', {'k226','k102_1'})])
def test_only_declared_constants_change_in_serialized_native_sbml(scenario, changed):
    libsbml = pytest.importorskip('libsbml')
    if not SOURCE.is_file():
        pytest.skip('Pinned native SBML is on the compute server')
    source = SOURCE.read_text()
    assert apply_myc_protein_kinetics_sbml(source, 'current') == source
    variant = apply_myc_protein_kinetics_sbml(source, scenario)
    documents = [libsbml.readSBMLFromString(s) for s in (source, variant)]
    native, revised = [d.getModel() for d in documents]
    diff = {p.getId() for p in native.getListOfParameters() if revised.getParameter(p.getId()).getValue() != p.getValue()}
    assert diff == changed
    for name in changed:
        assert revised.getParameter(name).getValue() == native.getParameter(name).getValue()/2
    assert revised.getSpecies('cMyc').getInitialConcentration() == native.getSpecies('cMyc').getInitialConcentration()
    with pytest.raises(ValueError):
        apply_myc_protein_kinetics_sbml(variant, scenario)


def test_saved_scenarios_compare_both_stocks_and_normalizations_and_reconcile_the_chase():
    import json
    from math import log2

    root = SOURCE.parents[3]
    outcomes = json.loads((root / 'results/myc_protein_kinetics_scenarios.json').read_text())
    sealed = json.loads((root / 'results/gross_myc_protein_kinetics_forecast.json').read_text())
    assert sealed['hours'] == [1, 4, 8, 24, 48] and sealed['preincubation_hours'] == 18
    current = outcomes['scenarios']['current']
    for name, scenario in outcomes['scenarios'].items():
        balance = scenario['starting_balance']
        loss, synthesis = kinetic_scales(name)
        assert balance['half_life_min'] == pytest.approx(10./loss)
        assert balance['initial_copies'] == current['starting_balance']['initial_copies']
        assert balance['fixed_input_equilibrium_copies'] == pytest.approx(
            current['starting_balance']['fixed_input_equilibrium_copies'] * synthesis / loss)
        for minute, fold in zip(scenario['chase']['minutes'], scenario['chase']['remaining_fold']):
            assert fold == pytest.approx(2.**(-minute/balance['half_life_min']), abs=1.e-7)
        predictions = sealed['models'][name]
        assert predictions['sbml_sha256'] == scenario['sbml_sha256']
        copies = predictions['protein_copies_including_time_zero']
        assert copies['EGF'][0] == copies['PBS'][0] == predictions['prepared_cMyc_copies']
        assert len(copies['EGF']) == len(copies['PBS']) == 6
        assert predictions['egf_over_pbs_fold'] == pytest.approx([a/b for a,b in zip(copies['EGF'][1:],copies['PBS'][1:])])
        assert max(abs(log2(x/y)) for x,y in zip(scenario['arms']['EGF']['rna_fold'],
                                                  current['arms']['EGF']['rna_fold'])) < .001
    assert outcomes['fixed_input_equilibrium_start_max_abs_log2_difference_between_slow_scenarios'][
        'matched_EGF_over_vehicle'] < .001
