import sys

import libsbml
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_egfr_ras_input_flux import exchange_group, pool_change, stoichiometries


def test_ras_binding_and_dissociation_preserve_active_moiety():
    weights={'RasT_CRaf':1,'RasT':1,'RasT_NF1':1,'RasT_CRaf_CRaf':2}
    assert pool_change({'RasT_CRaf_CRaf':1},{'RasT_CRaf':2},weights)==0
    assert pool_change({'RasT_CRaf':1}, {'RasT':1,'CRaf':1}, weights) == 0
    assert pool_change({'RasD_DAG_GRP':1}, {'RasT':1,'DAG_GRP':1}, weights) == 1
    assert pool_change({'RasT_NF1':2}, {'RasD':2,'NF1':2}, weights) == -2


def test_routes_assign_receptor_identity_and_basal_exchange():
    for carrier,expected in [('pEE1EE1int_G2_SOS_RasD','WT_EGFR'),('pINS_Isr_Isr_IRS_G2_SOS_RasD','insulin_receptor'),
                             ('pIIrIr_IRS_G2_SOS_RasD','IGF_receptor'),('pPPrPr_G2_SOS_RasD','other_RTK'),
                             ('RasD','basal_exchange'),('RasD_DAG_GRP','DAG_RasGRP')]:
        assert exchange_group(carrier)==expected
    with pytest.raises(ValueError):
        exchange_group('unknown_RasD_complex')


def test_repeated_sbml_reactants_count_twice():
    doc=libsbml.SBMLDocument(3,2)
    model=doc.createModel()
    rx=model.createReaction()
    for factor in [1.,1.]:
        sub=rx.createReactant()
        sub.setSpecies('RasT_CRaf')
        sub.setStoichiometry(factor)
    assert stoichiometries(rx.getListOfReactants())=={'RasT_CRaf':2.}
