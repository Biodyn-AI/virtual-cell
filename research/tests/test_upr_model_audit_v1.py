"""Static ownership fixtures only; no rates, solvers or imported source code."""
import importlib.util
from pathlib import Path
import libsbml
import pytest

ROOT=Path(__file__).parents[1]
spec=importlib.util.spec_from_file_location('upr_static',ROOT/'scripts/audit_upr_source_v1.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def toy():
    doc=libsbml.SBMLDocument(2,4);model=doc.createModel();model.setId('toy')
    compartment=model.createCompartment();compartment.setId('cell');compartment.setSize(1);compartment.setConstant(True)
    for name in ['RNAu','RNAs','protein']:
        species=model.createSpecies();species.setId(name);species.setCompartment('cell');species.setInitialAmount(0)
    for name,left,right,law in [('splice','RNAu','RNAs','RNAu'),('translation',None,'protein','RNAs')]:
        reaction=model.createReaction();reaction.setId(name);reaction.setReversible(False)
        if left:reference=reaction.createReactant();reference.setSpecies(left);reference.setStoichiometry(1)
        reference=reaction.createProduct();reference.setSpecies(right);reference.setStoichiometry(1)
        reaction.createKineticLaw().setMath(libsbml.parseL3Formula(law))
    return doc


def test_spliced_rna_formation_is_a_transfer_not_a_new_chain_source():
    document=toy();model=document.getModel()
    row=audit.owners(model,'RNAs')[0]
    assert row['id']=='splice' and row['reactants']==[['RNAu',1.0]]
    row=audit.owners(model,'protein')[0]
    assert row['id']=='translation' and row['reactants']==[] and row['math']=='RNAs'


def test_net_zero_products_do_not_create_a_birth_owner():
    document=toy();model=document.getModel();reaction=model.getReaction('translation')
    reference=reaction.createReactant();reference.setSpecies('protein');reference.setStoichiometry(1)
    assert audit.owners(model,'protein')==[]
