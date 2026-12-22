"""Birth amounts must integrate gross production rather than net protein change."""

import numpy as np
import pytest
import antimony
import libsbml

from vhcell.signaling_demand import PTENBirthRHS, simulate_birth_amounts


def fixture():
    text = '''model toy()
      compartment Cytoplasm = 2;
      species m_PTEN in Cytoplasm, EIF4E in Cytoplasm, PTEN in Cytoplasm;
      m_PTEN=3; EIF4E=8; PTEN=10;
      k104_1=0.5; k104_2=2;
      vTL102: -> PTEN; k104_1*m_PTEN*(EIF4E/(k104_2+EIF4E))*Cytoplasm;
      decayRNA: m_PTEN ->; 0.1*m_PTEN*Cytoplasm;
      decayProtein: PTEN ->; 0.3*PTEN*Cytoplasm;
    end'''
    assert antimony.loadAntimonyString(text) >= 0, antimony.getLastError()
    document = libsbml.readSBMLFromString(antimony.getSBMLString('toy'))
    model = document.getModel()
    definition = model.createUnitDefinition()
    definition.setId('nanomole')
    unit = definition.createUnit()
    unit.setKind(libsbml.UNIT_KIND_MOLE)
    unit.setExponent(1)
    unit.setScale(-9)
    unit.setMultiplier(1)
    model.setSubstanceUnits('nanomole')
    model.setTimeUnits('second')
    model.setVolumeUnits('litre')
    for species in model.getListOfSpecies():
        species.setSubstanceUnits('nanomole')
    model.getCompartment('Cytoplasm').setUnits('litre')
    return libsbml.writeSBMLToString(document)


def test_wrong_amount_unit_cannot_be_silently_read_as_nanomoles():
    document = libsbml.readSBMLFromString(fixture())
    document.getModel().getSpecies('PTEN').setSubstanceUnits('mole')
    with pytest.raises(ValueError, match='unit'):
        PTENBirthRHS(libsbml.writeSBMLToString(document), {})


def test_gross_birth_is_positive_when_net_protein_is_declining():
    rhs = PTENBirthRHS(fixture(), {})
    rates = rhs(0, rhs.initial_state)
    assert rates[rhs.protein] == pytest.approx(-1.8)
    assert rates[-1] == pytest.approx(1.2)
    # Native mode changes none of the existing concentration derivatives.
    np.testing.assert_array_equal(rates[:-1], rhs.base(0, rhs.initial_state[:-1]))


def test_exact_amount_integral_and_one_owned_birth_under_ablation():
    times = np.linspace(0, 20, 41)
    sbml = fixture()
    active = simulate_birth_amounts(sbml, {}, times, rtol=1e-9)
    expected_integral = 12 * (-np.expm1(-0.1 * times)) * 2e-9
    np.testing.assert_allclose(active['cumulative_birth_mol'], expected_integral, rtol=2e-8, atol=1e-16)
    inactive = simulate_birth_amounts(sbml, {}, times, birth_mode='off', rtol=1e-9)
    np.testing.assert_array_equal(inactive['cumulative_birth_mol'], 0)
    index = inactive['species'].index('PTEN')
    np.testing.assert_allclose(inactive['native_concentrations'][:, index], 10*np.exp(-0.3*times), rtol=1e-7)


def test_direct_rhs_checks_arrays_before_native_setter(monkeypatch):
    rhs = PTENBirthRHS(fixture(), {})
    monkeypatch.setattr(rhs, 'base', lambda *args: pytest.fail('Invalid state reached the native setter'))
    for state in [np.zeros(2), np.zeros((1, 4)), np.full(4, np.nan)]:
        with pytest.raises(ValueError):
            rhs(0, state)
    with pytest.raises(ValueError):
        rhs(np.inf, rhs.initial_state)
