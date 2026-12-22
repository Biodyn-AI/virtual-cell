import sys
from pathlib import Path

import libsbml
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from rb_rna_network import install


def tiny_parent():
    doc=libsbml.SBMLDocument(3,2)
    m=doc.createModel();m.setId('test')
    c=m.createCompartment();c.setId('Cytoplasm');c.setSize(1.);c.setConstant(True)
    for key,value in [('cycle_response_seconds',28800.),('dusp6_activity_scale',1.)]:
        p=m.createParameter();p.setId(key);p.setValue(value);p.setConstant(True)
    s=m.createSpecies();s.setId('m_MYC');s.setCompartment('Cytoplasm');s.setInitialConcentration(1.)
    s.setConstant(False);s.setBoundaryCondition(False);s.setHasOnlySubstanceUnits(False)
    r=m.createReaction();r.setId('vTC1');r.setReversible(False)
    p=r.createProduct();p.setSpecies('m_MYC');p.setStoichiometry(1.);p.setConstant(True)
    r.createKineticLaw().setMath(libsbml.parseL3Formula('Cytoplasm'))
    return libsbml.writeSBMLToString(doc)


def test_program_modifies_only_requested_birth_and_starts_in_vehicle():
    parent=tiny_parent()
    xml,bindings=install(parent,{'MYC':(.5,1.5)})
    model=libsbml.readSBMLFromString(xml).getModel().clone()
    assert bindings=={'MYC':'vTC1'}
    assert model.getNumSpecies()==3 and model.getNumReactions()==5
    assert model.getParameter('palbo_first_input').getValue()==model.getParameter('palbo_late_input').getValue()==0.
    assert model.getReaction('vTC1').getNumModifiers()==2
    with pytest.raises(ValueError):
        install(parent,{'missing':(1.,1.)})
    with pytest.raises(ValueError):
        install(parent,{'MYC':(0.,1.)})
