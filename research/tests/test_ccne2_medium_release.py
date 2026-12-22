from pathlib import Path
import sys

import libsbml
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_ccne2_medium_release import alter_promoter,cdk_rate
from fit_erk_rna_response import background
from score_flat90_transfer import RESULTS
from vhcell.rna_regulation_profiles import build_research_profile


def test_slow_promoter_and_unit_e2f_gate_preserve_all_other_reactions():
    xml,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    slow=libsbml.readSBMLFromString(alter_promoter(xml,'slow')).getModel()
    gated=libsbml.readSBMLFromString(alter_promoter(xml,'gated')).getModel()
    assert slow.getParameter('flat_transient_gain_CCNE2').getValue()==0
    diffs=[r for r in gated.getListOfReactions() if r.getKineticLaw().getFormula()!=slow.getReaction(r.getId()).getKineticLaw().getFormula()]
    assert len(diffs)==1 and diffs[0].getProduct(0).getSpecies()=='m_CCNE2'
    assert {m.getSpecies() for m in diffs[0].getListOfModifiers()}>={'E2F','pRB','pRBp'}
    assert cdk_rate(gated)==pytest.approx(cdk_rate(slow))
