from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_rasgrp3_response import edited_gain
from fit_erk_rna_response import background
from score_flat90_transfer import RESULTS
from vhcell.rna_regulation_profiles import build_research_profile
import libsbml


def test_only_existing_rasgrp3_transient_promoter_gain_changes():
    parent,_=build_research_profile(background(),'flat90-pol2',RESULTS)
    newer=edited_gain(parent,-2.)
    d1=libsbml.readSBMLFromString(parent);d2=libsbml.readSBMLFromString(newer)
    old=d1.getModel();new=d2.getModel()
    changed=[p.getId() for p in old.getListOfParameters() if p.getValue()!=new.getParameter(p.getId()).getValue()]
    assert changed==['flat_transient_gain_RASGRP3'] and new.getParameter(changed[0]).getValue()==-2.
    assert libsbml.formulaToL3String(old.getReaction('vTCd83').getKineticLaw().getMath())==libsbml.formulaToL3String(new.getReaction('vTCd83').getKineticLaw().getMath())
    with pytest.raises(ValueError):
        edited_gain(parent,-9.)
