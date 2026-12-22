"""ATP transfer retains bound phosphate; removal and protein loss differ."""

import numpy as np
import pytest

from vhcell.phosphate_chemistry import phosphorylation_currency_ledger


def check(initial, final, addition, removal, loss):
    return phosphorylation_currency_ledger(initial,final,addition,removal,loss)


def test_two_transfers_one_removal_and_export_balance_every_element_and_charge():
    ledger = check(1.,1.5,2.,1.,.5)
    assert ledger['currency_mol'] == {'ATP':-2.,'ADP':2.,'water':-1.,'Pi_release_equivalent':1.,'proton':2.}
    assert ledger['bound_phosphate_change_mol'] == .5
    assert ledger['phosphorylated_material_export_P_mol'] == .5
    assert max(abs(value) for value in ledger['element_and_charge_residual_mol'].values()) == 0
    assert ledger['free_Pi_state_written'] is False


def test_initial_stock_can_release_phosphate_without_consuming_or_regenerating_ATP():
    ledger = check(2.,1.,0.,1.,0.)
    assert ledger['currency_mol']['ATP'] == ledger['currency_mol']['ADP'] == 0
    assert ledger['currency_mol']['Pi_release_equivalent'] == 1
    assert ledger['currency_mol']['water'] == -1
    assert ledger['currency_mol']['proton'] == 0
    assert not any(ledger['element_and_charge_residual_mol'].values())


def test_phosphoprotein_exit_exports_the_group_without_free_phosphate_credit():
    ledger = check(2.,1.,0.,0.,1.)
    assert ledger['phosphorylated_material_export_P_mol'] == 1
    assert not any(ledger['currency_mol'].values())
    assert not any(ledger['element_and_charge_residual_mol'].values())


def test_new_phosphorylation_keeps_the_phosphate_on_protein():
    ledger = check(0.,2.,2.,0.,0.)
    assert ledger['currency_mol']['Pi_release_equivalent'] == 0
    assert ledger['bound_phosphate_change_mol'] == 2
    assert ledger['currency_mol']['proton'] == 2
    assert not any(ledger['element_and_charge_residual_mol'].values())


def test_unaccounted_stock_change_or_duplicate_transfer_is_rejected():
    with pytest.raises(ValueError,match='inventory'):
        check(1.,1.51,2.,1.,.5)
    with pytest.raises(ValueError,match='inventory'):
        check(0.,2.,4.,0.,0.)


@pytest.mark.parametrize('invalid', [-1.,np.nan,np.inf,True,'1',1+1j])
def test_nonphysical_or_ambiguous_amounts_fail_before_chemical_mapping(invalid):
    with pytest.raises(ValueError): check(0.,0.,invalid,0.,0.)
