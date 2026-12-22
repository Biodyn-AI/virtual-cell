"""Pool checks retain binding and unequal source volume factors."""

import importlib.util
from fractions import Fraction
from pathlib import Path

import antimony
import libsbml
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    'dusp6_pool_audit', Path(__file__).parents[1] / 'scripts/audit_dusp6_pool.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def fixture():
    text = '''model pool()
      compartment Cytoplasm=3, Nucleus=1;
      species m_DUSP6 in Cytoplasm, EIF4E in Cytoplasm, MKP3 in Cytoplasm;
      species pERK_MKP3 in Cytoplasm, ppERK_MKP3 in Cytoplasm;
      species ERK in Cytoplasm, pERK in Cytoplasm, ppERK in Cytoplasm;
      m_DUSP6=2; EIF4E=8; MKP3=10; pERK_MKP3=2; ppERK_MKP3=0;
      ERK=1; pERK=2; ppERK=3;
      k94_1=.5; k94_2=2; k221=.3; k2425=.3; k2426=.3; k2953=.4;
      vTL92: -> MKP3; k94_1*m_DUSP6*(EIF4E/(k94_2+EIF4E))*Cytoplasm;
      vTLCd78: MKP3 ->; k221*MKP3*Nucleus;
      vPd76: pERK_MKP3 ->; k2425*pERK_MKP3*Cytoplasm;
      vPd77: ppERK_MKP3 ->; k2426*ppERK_MKP3*Cytoplasm;
      vP64: MKP3+pERK -> pERK_MKP3; .1*MKP3*pERK*Cytoplasm;
      vP65: pERK_MKP3 -> MKP3+pERK; .2*pERK_MKP3*Cytoplasm;
      vP66: pERK_MKP3 -> MKP3+ERK; .3*pERK_MKP3*Cytoplasm;
      vP68: ppERK_MKP3 -> MKP3+ppERK; .2*ppERK_MKP3*Cytoplasm;
      vP69: ppERK_MKP3 -> MKP3+pERK; .3*ppERK_MKP3*Cytoplasm;
      vTC92: -> m_DUSP6; .6*Cytoplasm;
      vTCd92: m_DUSP6 ->; k2953*m_DUSP6*Cytoplasm;
    end'''
    assert antimony.loadAntimonyString(text) >= 0, antimony.getLastError()
    document = libsbml.readSBMLFromString(antimony.getSBMLString('pool'))
    model = document.getModel()
    definition = model.createUnitDefinition(); definition.setId('nanomole')
    unit = definition.createUnit(); unit.setKind(libsbml.UNIT_KIND_MOLE)
    unit.setExponent(1); unit.setScale(-9); unit.setMultiplier(1)
    model.setSubstanceUnits('nanomole'); model.setVolumeUnits('litre')
    model.setTimeUnits('second')
    for compartment in model.getListOfCompartments(): compartment.setUnits('litre')
    for species in model.getListOfSpecies(): species.setSubstanceUnits('nanomole')
    for reaction in model.getListOfReactions(): reaction.setReversible(False)
    return libsbml.writeSBMLToString(document)


def test_source_uses_effective_free_decay_and_all_bound_pool_states():
    source = audit.audit_source(fixture())
    assert source['protein_pool_species'] == ['MKP3', 'pERK_MKP3', 'ppERK_MKP3']
    assert source['protein_effective_decay_s_inverse'] == pytest.approx([.1, .3, .3])
    assert source['rna_decay_s_inverse'] == .4
    assert source['initial_protein_pool_nM'] == 12
    assert source['free_decay_uses_nuclear_volume']
    assert source['protein_pool_stoichiometry']['vP64'] == 0
    low, high = source['protein_decay_comparison_interval_s_inverse']
    exact_free = Fraction.from_float(.3)/3
    assert Fraction.from_float(low) <= exact_free <= Fraction.from_float(high)
    assert Fraction.from_float(high) >= Fraction.from_float(.3)


@pytest.mark.parametrize('mutation', ['extra_birth', 'different_death_law',
    'local_shadow', 'clamped_bound_state', 'wrong_units', 'extra_rna_sink'])
def test_source_pool_changes_fail_instead_of_silently_reinterpreting(mutation):
    document = libsbml.readSBMLFromString(fixture()); model = document.getModel()
    if mutation == 'extra_birth':
        ref = model.getReaction('vP66').createProduct()
        ref.setSpecies('MKP3'); ref.setStoichiometry(1); ref.setConstant(True)
    elif mutation == 'different_death_law':
        model.getReaction('vTLCd78').getKineticLaw().setMath(
            libsbml.parseL3Formula('k221 * MKP3 * Cytoplasm'))
    elif mutation == 'local_shadow':
        local = model.getReaction('vTLCd78').getKineticLaw().createLocalParameter()
        local.setId('k221'); local.setValue(.9)
    elif mutation == 'clamped_bound_state':
        model.getSpecies('pERK_MKP3').setBoundaryCondition(True)
    elif mutation == 'wrong_units':
        model.getCompartment('Nucleus').setUnits('metre')
    else:
        reaction = model.createReaction(); reaction.setId('extra'); reaction.setReversible(False)
        ref = reaction.createReactant(); ref.setSpecies('m_DUSP6')
        ref.setStoichiometry(1); ref.setConstant(True)
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula('m_DUSP6'))
    with pytest.raises(ValueError): audit.audit_source(libsbml.writeSBMLToString(document))


def test_comparison_bounds_cover_variable_pool_partition_without_rate_interpolation():
    times = np.array([0., .1, .5, 2., 5.])
    # Independent closed solutions for both constant extreme loss rates and an
    # intermediate partition. Their integrals share the same birth measure.
    initial, birth = 7., .6
    cumulative = birth * times
    for decay in [.1, .2, .3]:
        pool = initial*np.exp(-decay*times) + birth/decay*(-np.expm1(-decay*times))
        assert audit.check_pool(times, cumulative, pool, [.1, .3])['passed']
    wrong_pool = initial + cumulative
    assert not audit.check_pool(times, cumulative, wrong_pool, [.1, .3])['passed']


def test_zero_birth_has_decay_interval_and_common_rate_collapses_to_exact_decay():
    times = np.array([0., 1., 2.])
    pool = 3*np.exp(-.2*times)
    report = audit.check_pool(times, np.zeros(3), pool, [.2, .2])
    assert report['passed'] and report['maximum_bound_width_mol'] == 0
    assert report['inferred_gross_death_mol'] == pytest.approx(3-pool[-1])


@pytest.mark.parametrize('bounds', [[.3,.1], [-.1,.3], [0,np.inf], [0]])
def test_bad_decay_intervals_are_rejected(bounds):
    with pytest.raises(ValueError):
        audit.check_pool([0,1], [0,1], [1,1], bounds)
