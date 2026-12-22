"""Source-preserving phosphate observers: stock, gross release and export."""

import antimony
import libsbml
import numpy as np
import pytest

from vhcell.erk_phosphate import PhosphateLedger, NativePhosphateObserver, simulate_phosphate_ledger


def fixture(reactions, initial='U=10; P=0; Q=0;', parameters='kf=.4; kd=.2; kt=.3; kl=.1;'):
    text = '''model phosphate()
      compartment Cytoplasm=2, Nucleus=5;
      species U in Cytoplasm, P in Cytoplasm, Q in Nucleus;
    '''+initial+parameters+reactions+'\nend'
    assert antimony.loadAntimonyString(text) >= 0, antimony.getLastError()
    document = libsbml.readSBMLFromString(antimony.getSBMLString('phosphate'))
    model = document.getModel(); definition = model.createUnitDefinition(); definition.setId('nanomole')
    unit = definition.createUnit(); unit.setKind(libsbml.UNIT_KIND_MOLE)
    unit.setExponent(1); unit.setScale(-9); unit.setMultiplier(1)
    model.setSubstanceUnits('nanomole'); model.setTimeUnits('second'); model.setVolumeUnits('litre')
    for compartment in model.getListOfCompartments(): compartment.setUnits('litre')
    for species in model.getListOfSpecies(): species.setSubstanceUnits('nanomole')
    for reaction in model.getListOfReactions(): reaction.setReversible(False)
    return document


WEIGHTS = {'U': 0, 'P': 1, 'Q': 1}


def text(document): return libsbml.writeSBMLToString(document)


def test_native_rhs_bitwise_unchanged_and_three_independent_phosphate_owners():
    source = text(fixture('add: U -> P; kf*U*Cytoplasm; release: P -> U; kd*P*Cytoplasm; loss: Q ->; kl*Q*Nucleus;', 'U=10; P=2; Q=3;'))
    ledger = PhosphateLedger(source, WEIGHTS, ['loss']); rhs = NativePhosphateObserver(source, {}, ledger)
    for factor in [1, 1.0001]:
        state = rhs.initial_state.copy(); state[:-3] *= factor; state[-3:] = [3, 4, 5]
        derivative = rhs(2, state)
        np.testing.assert_array_equal(derivative[:-3], rhs.base(2, state[:-3]))
        np.testing.assert_allclose(derivative[-3:]*2e-9, np.array([8, .8, 1.5])*1e-9*factor, rtol=1e-14)
        expected = np.dot(ledger.inventory_coefficients(rhs.base.species), derivative[:-3])
        assert expected == pytest.approx(np.dot([1, -1, -1], derivative[-3:]*2e-9), rel=1e-14)


def test_one_way_addition_plus_protein_loss_matches_analytic_gross_counters():
    source = text(fixture('add: U -> P; kf*U*Cytoplasm; loss: P ->; kl*P*Cytoplasm;'))
    ledger = PhosphateLedger(source, WEIGHTS, ['loss']); times = np.linspace(0, 10, 41)
    trace = simulate_phosphate_ledger(source, {}, times, ledger, rtol=1e-9)
    assert trace['native_RHS_initial_and_nearby_bitwise_unchanged'] is True
    assert trace['instantaneous_inventory_identity_maximum_normalized_error'] <= 1
    unphosphorylated = 10*np.exp(-.4*times)
    phosphorylated = 10*.4/(.1-.4)*(np.exp(-.4*times)-np.exp(-.1*times))
    addition = (10-unphosphorylated)*2e-9
    np.testing.assert_allclose(trace['phosphate_inventory_mol'], phosphorylated*2e-9, rtol=1e-7, atol=1e-18)
    np.testing.assert_allclose(trace['cumulative_phosphate_mol'][:, 0], addition, rtol=1e-7, atol=1e-18)
    np.testing.assert_array_equal(trace['cumulative_phosphate_mol'][:, 1], np.zeros(len(times)))
    np.testing.assert_allclose(trace['cumulative_phosphate_mol'][:, 2], addition-phosphorylated*2e-9, rtol=1e-7, atol=1e-18)
    assert trace['maximum_inventory_balance_normalized_error'] <= 1


def test_unequal_volume_transport_changes_neither_phosphate_stock_nor_counters():
    source = text(fixture('transport: P -> Q; kt*P*Cytoplasm;', 'U=0; P=3; Q=0;'))
    ledger = PhosphateLedger(source, WEIGHTS, []); times = np.linspace(0, 10, 21)
    trace = simulate_phosphate_ledger(source, {}, times, ledger, rtol=1e-9)
    np.testing.assert_allclose(trace['phosphate_inventory_mol'], np.full(len(times), 6e-9), rtol=1e-9)
    np.testing.assert_array_equal(trace['cumulative_phosphate_mol'], np.zeros((len(times), 3)))
    observed = trace['native_concentrations'][:, trace['species'].index('Q')]
    np.testing.assert_allclose(observed, 3*2/5*(-np.expm1(-.3*times)), rtol=1e-7, atol=1e-15)


def test_double_site_release_and_double_site_protein_loss_are_different_owners():
    for is_loss in [False, True]:
        reaction = 'remove: Q ->; kl*Q*Nucleus;' if is_loss else 'remove: Q -> U; kl*Q*Nucleus;'
        source = text(fixture(reaction, 'U=0; P=0; Q=4;'))
        ledger = PhosphateLedger(source, {'U': 0, 'P': 1, 'Q': 2}, ['remove'] if is_loss else [])
        times = np.linspace(0, 5, 21); trace = simulate_phosphate_ledger(source, {}, times, ledger, rtol=1e-9)
        expected = 2*4*5e-9*(-np.expm1(-.1*times))
        owner = 2 if is_loss else 1
        np.testing.assert_allclose(trace['cumulative_phosphate_mol'][:, owner], expected, rtol=1e-7, atol=1e-18)
        np.testing.assert_array_equal(trace['cumulative_phosphate_mol'][:, 0], np.zeros(len(times)))
        np.testing.assert_array_equal(trace['cumulative_phosphate_mol'][:, 3-owner], np.zeros(len(times)))


def test_zero_transfer_preserves_literal_zero_addition_with_positive_removal():
    source = text(fixture('add: U -> P; 0*U*Cytoplasm; release: P -> U; kd*P*Cytoplasm;', 'U=1; P=2; Q=0;'))
    ledger = PhosphateLedger(source, WEIGHTS, [])
    trace = simulate_phosphate_ledger(source, {}, np.linspace(0, 5, 11), ledger, rtol=1e-9)
    np.testing.assert_array_equal(trace['cumulative_phosphate_mol'][:, 0], np.zeros(11))
    assert trace['cumulative_phosphate_mol'][-1, 1] > 0


@pytest.mark.parametrize('corruption', ['wrong_substance', 'wrong_extent', 'bad_weight', 'missing_state',
    'unassigned_loss', 'nonexit_loss', 'hidden_reaction_rate', 'clamped', 'dynamic_stoichiometry'])
def test_unsupported_source_contracts_are_rejected_before_native_engine(corruption):
    document = fixture('add: U -> P; kf*U*Cytoplasm; loss: P ->; kl*P*Cytoplasm;')
    model = document.getModel(); weights = WEIGHTS.copy(); losses = ['loss']
    if corruption == 'wrong_substance': model.getSpecies('P').setSubstanceUnits('mole')
    elif corruption == 'wrong_extent': model.setExtentUnits('mole')
    elif corruption == 'bad_weight': weights['P'] = -.1
    elif corruption == 'missing_state': weights['absent'] = 1
    elif corruption == 'unassigned_loss': losses = ['missing']
    elif corruption == 'nonexit_loss': losses = ['add']
    elif corruption == 'hidden_reaction_rate': model.getReaction('add').getKineticLaw().setMath(libsbml.parseL3Formula('loss'))
    elif corruption == 'clamped': model.getSpecies('P').setBoundaryCondition(True)
    else: model.getReaction('add').getProduct(0).setConstant(False)
    with pytest.raises(ValueError): PhosphateLedger(text(document), weights, losses)


def test_counter_dependency_sparsity_and_jacobian_match_direct_differences():
    from vhcell.signaling_sparse import BoundedSparseJacobian
    source = text(fixture('add: U -> P; kf*U*Cytoplasm; loss: Q ->; kl*Q*Nucleus;', 'U=3; P=2; Q=4;'))
    rhs = NativePhosphateObserver(source, {}, PhosphateLedger(source, WEIGHTS, ['loss']))
    state = rhs.initial_state; jacobian = BoundedSparseJacobian(rhs)(0, state).toarray()
    for column in range(len(state)):
        shifted = state.copy(); shifted[column] += 1e-5
        difference = (rhs(0, shifted)-rhs(0, state))/1e-5
        np.testing.assert_allclose(jacobian[:, column], difference, rtol=2e-6, atol=1e-10)
    np.testing.assert_array_equal(jacobian[:-3, -3:], np.zeros((3, 3)))


def test_invalid_state_does_not_reach_native_evaluation(monkeypatch):
    source = text(fixture('add: U -> P; kf*U*Cytoplasm;'))
    rhs = NativePhosphateObserver(source, {}, PhosphateLedger(source, WEIGHTS, []))
    monkeypatch.setattr(rhs, 'base', lambda *args: pytest.fail('Invalid state reached native evaluation'))
    for state in [np.zeros(2), np.zeros((1, 6)), np.full(6, np.nan)]:
        with pytest.raises(ValueError): rhs(0, state)

