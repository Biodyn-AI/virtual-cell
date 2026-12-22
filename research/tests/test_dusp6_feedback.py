"""The optional SBML model must implement the same effective law as RNA replay."""
from pathlib import Path
import sys

import numpy as np
import pytest

libsbml = pytest.importorskip("libsbml")
rr = pytest.importorskip("roadrunner")
from vhcell.dusp6_memory import Dusp6Memory
from vhcell.dusp6_feedback import ACTIVITY, build_feedback_sbml

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data/sparced/jupyter_notebooks/SPARCEDo4a_v1.xml'


@pytest.fixture(scope="module")
def models():
    if not SOURCE.is_file():
        pytest.skip("Requires the pinned SPARCED source on the compute server")
    source = SOURCE.read_text()
    settings = Dusp6Memory(0.6, 700., 0.002126996277369377)
    revised = build_feedback_sbml(source, settings)
    return source, revised, settings


def test_surgical_sbml_edit(models):
    original, revised, _ = models
    docs = [libsbml.readSBMLFromString(x) for x in (original, revised)]
    a, b = [doc.getModel() for doc in docs]
    assert b.getNumSpecies() == a.getNumSpecies() + 1
    assert b.getNumReactions() == a.getNumReactions() + 2
    for old in a.getListOfReactions():
        if old.getId() != "vTC92":
            assert old.toSBML() == b.getReaction(old.getId()).toSBML()
    assert b.getSpecies(ACTIVITY).getInitialConcentration() == 0
    assert b.getSpecies(ACTIVITY).getCompartment() == 'Cytoplasm'
    assert b.getReaction('vTC92').getModifier(3).getSpecies() == ACTIVITY


def test_bad_source_rejected(models):
    source, revised, settings = models
    for invalid in (revised, source.replace('id="vTC92"', 'id="lost_RNA_birth"')):
        with pytest.raises(ValueError):
            build_feedback_sbml(invalid, settings)


def test_executable_rates_match_reference(models):
    original, revised, settings = models
    native, edited = [rr.RoadRunner(x) for x in (original, revised)]
    native_rates, edited_rates = [dict(zip(model.model.getFloatingSpeciesIds(),
                              model.model.getFloatingSpeciesConcentrationRates())) for model in (native, edited)]
    np.testing.assert_allclose([edited_rates[n] for n in native_rates], list(native_rates.values()), rtol=1e-11, atol=1e-14)
    for erk, rsk, activity in [(0., 0., 0.), (0.2, 0.5, 0.8), (42., 12., 0.3)]:
        for name, value in [('ppERKnuc', erk), ('pRSKnuc', rsk), (ACTIVITY, activity)]:
            edited['['+name+']'] = value
        z = (erk / edited['k2812_3'])**edited['k2812_4'] + (rsk / edited['k2812_5'])**edited['k2812_6']
        target = settings.rhs((activity, edited['[m_DUSP6]']), z/(1+z), edited['[ag_DUSP6]'],
                              edited['k2812_1'], edited['k2812_2'], edited['k2953'])
        actual = [(edited['dusp6_activity_birth']-edited['dusp6_activity_loss'])/edited['Cytoplasm'],
                  (edited['vTC92']-edited['vTCd92'])/edited['Cytoplasm']]
        np.testing.assert_allclose(actual, target, rtol=1e-11, atol=1e-15)


def test_cli_exclusive_export(models, tmp_path):
    import subprocess
    destination = tmp_path / 'already_used.xml'
    destination.write_text('previous')
    invocation = subprocess.run([sys.executable, str(ROOT/'scripts/simulate_dusp6_feedback.py'),
                                 '--export-sbml', str(destination)], cwd=ROOT, capture_output=True)
    assert invocation.returncode != 0
    assert b'File exists' in invocation.stderr
    assert destination.read_text() == 'previous'


def test_glycolysis_scenario_is_limited_to_the_tested_dose(models):
    import runpy
    sys.path.insert(0,str(ROOT/'scripts'))
    controls = runpy.run_path(str(ROOT/'scripts/simulate_dusp6_feedback.py'))['metabolic_parameters']
    base = controls(None, 0.)
    assert controls(0.2, 0.) == base
    changed = controls(0.2, 1.56)
    assert [k for k in base if changed[k] != base[k]] == ['PKM2_Conc']
    assert changed['PKM2_Conc'] == pytest.approx(0.2*base['PKM2_Conc'])
    with pytest.raises(ValueError):
        controls(0.2,3.12)


def test_custom_cell_response_requires_unambiguous_exposure_grid(models):
    import runpy
    sys.path.insert(0,str(ROOT/'scripts'))
    protocol = runpy.run_path(str(ROOT/'scripts/simulate_dusp6_feedback.py'))['response_protocol']
    assert protocol('EGF', 1.56, '0,15,90', True) == ('E', (1.56, 0.), [0.,15.,90.])
    assert protocol('HGF', 0., '0,30', False) == ('HGF', (0.,), [0.,30.])
    for args in [('EGF', -1., '0,2', False), ('HGF', 1.56, '0,2', True),
                 ('EGF', 1., '0,2', True), ('EGF', 1.56, '1,2', False),
                 ('EGF', 1.56, '0,2,2', False), ('EGF', 1.56, '0,inf', False)]:
        with pytest.raises(ValueError):
            protocol(*args)


def test_preparation_carries_all_stocks_and_starts_a_new_birth_meter(models):
    import runpy
    sys.path.insert(0,str(ROOT/'scripts'))
    carry = runpy.run_path(str(ROOT/'scripts/simulate_dusp6_feedback.py'))['metabolic_pulse_state']
    prepared = np.arange(29,dtype=float)
    start = carry(prepared)
    np.testing.assert_array_equal(start[:-1],prepared[:-1])
    assert start[-1] == 0. and prepared[-1] == 28.
