"""Independent total-PTEN accounting must include bound protein and gross births."""

import importlib.util
from pathlib import Path

import antimony
import libsbml
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location('pten_pool_audit', Path(__file__).parents[1]/'scripts/audit_pten_pool.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def fixture():
    text = '''model pool()
      compartment Cytoplasm = 2;
      species m_PTEN in Cytoplasm, EIF4E in Cytoplasm, PTEN in Cytoplasm;
      species PIP3_PTEN in Cytoplasm, PIP3 in Cytoplasm, PIP2 in Cytoplasm;
      m_PTEN=3; EIF4E=8; PTEN=10; PIP3_PTEN=2; PIP3=1; PIP2=1;
      k104_1=0.5; k104_2=2; k228=0.3; k2414=0.3;
      k1739=0.1; k1740=1; k1741=10;
      vTL102: -> PTEN; k104_1*m_PTEN*(EIF4E/(k104_2+EIF4E))*Cytoplasm;
      vTLCd85: PTEN ->; k228*PTEN*Cytoplasm;
      vPd64: PIP3_PTEN ->; k2414*PIP3_PTEN*Cytoplasm;
      vP105: PIP3+PTEN -> PIP3_PTEN; k1739*PIP3*PTEN*Cytoplasm;
      vP106: PIP3_PTEN -> PIP3+PTEN; k1740*PIP3_PTEN*Cytoplasm;
      vP107: PIP3_PTEN -> PIP2+PTEN; k1741*PIP3_PTEN*Cytoplasm;
    end'''
    assert antimony.loadAntimonyString(text) >= 0, antimony.getLastError()
    document = libsbml.readSBMLFromString(antimony.getSBMLString('pool'))
    model = document.getModel()
    definition = model.createUnitDefinition()
    definition.setId('nanomole')
    unit = definition.createUnit()
    unit.setKind(libsbml.UNIT_KIND_MOLE)
    unit.setExponent(1)
    unit.setScale(-9)
    unit.setMultiplier(1)
    model.setSubstanceUnits('nanomole')
    model.setVolumeUnits('litre')
    model.setTimeUnits('second')
    model.getCompartment('Cytoplasm').setUnits('litre')
    for species in model.getListOfSpecies():
        species.setSubstanceUnits('nanomole')
    return libsbml.writeSBMLToString(document)


def test_constant_birth_closed_form_and_no_birth_exact_decay():
    times = np.array([0, .01, 1, 4, 20.])
    initial, rate, decay = 7., .6, .3
    cumulative = rate*times
    expected = initial*np.exp(-decay*times) + rate/decay*(-np.expm1(-decay*times))
    low, high = audit.birth_convolution_bounds(times, cumulative, initial, decay)
    assert np.all(low <= expected+1e-14)
    assert np.all(high >= expected-1e-14)
    low, high = audit.birth_convolution_bounds(times, np.zeros_like(times), initial, decay)
    np.testing.assert_allclose(low, initial*np.exp(-decay*times), rtol=1e-15)
    np.testing.assert_array_equal(low, high)


def test_endpoint_pulses_span_all_nonnegative_birth_schedules_without_interpolation():
    times = np.array([0., 2.])
    low, high = audit.birth_convolution_bounds(times, [0., 3.], 0., .5)
    assert low[-1] == pytest.approx(3*np.exp(-1))
    assert high[-1] == 3
    # The zero-decay limit is exactly the initial pool plus all gross births.
    low, high = audit.birth_convolution_bounds(times, [0., 3.], 7., 0.)
    np.testing.assert_array_equal(low, [7., 10.])
    np.testing.assert_array_equal(low, high)


@pytest.mark.parametrize('times,counter,initial,decay', [
    ([0, 1, 1], [0, 1, 2], 1, .3),
    ([1, 2], [0, 1], 1, .3),
    ([0, 1], [0, -1], 1, .3),
    ([0, 1], [1, 2], 1, .3),
    ([0, 1], [0, 1], -1, .3),
    ([0, 1], [0, np.nan], 1, .3),
    ([0, 1], [0, 1], 1, -.3),
])
def test_invalid_pool_or_event_inputs_rejected(times, counter, initial, decay):
    with pytest.raises(ValueError):
        audit.birth_convolution_bounds(times, counter, initial, decay)


def test_source_proves_both_pool_deaths_and_binding_cancellation():
    report = audit.audit_source(fixture())
    assert report['pool_species'] == ['PTEN', 'PIP3_PTEN']
    assert report['common_decay_s_inverse'] == .3
    assert report['cytoplasm_litre'] == 2
    assert report['pool_stoichiometry'] == {
        'vTL102': 1., 'vTLCd85': -1., 'vPd64': -1.,
        'vP105': 0., 'vP106': 0., 'vP107': 0.}


@pytest.mark.parametrize('mutation', ['unequal_decay', 'wrong_death_law', 'extra_birth', 'wrong_volume', 'wrong_units'])
def test_source_identity_changes_rejected(mutation):
    document = libsbml.readSBMLFromString(fixture())
    model = document.getModel()
    if mutation == 'unequal_decay':
        model.getParameter('k2414').setValue(.4)
    elif mutation == 'wrong_death_law':
        model.getReaction('vPd64').getKineticLaw().setMath(libsbml.parseL3Formula('k2414 * PTEN * Cytoplasm'))
    elif mutation == 'extra_birth':
        reference = model.getReaction('vP107').createProduct()
        reference.setSpecies('PTEN')
        reference.setStoichiometry(1)
        reference.setConstant(True)
    elif mutation == 'wrong_volume':
        compartment = model.createCompartment()
        compartment.setId('Nucleus')
        compartment.setSize(5)
        compartment.setConstant(True)
        model.getSpecies('PIP3_PTEN').setCompartment('Nucleus')
    else:
        model.getSpecies('PIP3_PTEN').setSubstanceUnits('mole')
    with pytest.raises(ValueError):
        audit.audit_source(libsbml.writeSBMLToString(document))


def test_pool_check_rejects_lost_bound_protein_and_duplicate_birth():
    times = np.array([0., 1., 2.])
    cumulative = .3*times
    expected = 7*np.exp(-.1*times)+3*(-np.expm1(-.1*times))
    good = audit.check_pool(times, cumulative, expected, .1)
    assert good['passed']
    # Losing bound PTEN or adding the same birth event twice must be visible.
    assert not audit.check_pool(times, cumulative, expected-[0, 1, 1], .1)['passed']
    assert not audit.check_pool(times, cumulative, expected+cumulative, .1)['passed']
