from pathlib import Path
import sys

import libsbml
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_palbo_synthesis_transfer import build
from fit_erk_rna_response import background
from score_flat90_transfer import RESULTS
from vhcell.rna_regulation_profiles import build_research_profile


def test_drug_response_is_neutral_at_zero_and_changes_only_eligible_births():
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    source,edited=build(parent,'shrunk')
    document=libsbml.readSBMLFromString(source);m=document.getModel()
    old=libsbml.readSBMLFromString(parent).getModel()
    assert m.getNumSpecies()==old.getNumSpecies()+1 and m.getNumReactions()==old.getNumReactions()+2
    assert m.getSpecies('cdk_inhibition_response').getInitialConcentration()==pytest.approx(0.,abs=1e-15) and m.getParameter('cdk_inhibition_input').getValue()==0.
    assert m.getSpecies('cdk_inhibition_response').getSubstanceUnits()==m.getSubstanceUnits()
    assert len(edited)==42 and 'CCNE2' not in edited
    for r in old.getListOfReactions():
        law=m.getReaction(r.getId()).getKineticLaw().getFormula()
        assert (law!=r.getKineticLaw().getFormula())==(r.getId() in edited.values())
