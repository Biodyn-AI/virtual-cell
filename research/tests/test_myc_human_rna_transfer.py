from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_myc_human_rna_transfer import kinetic_variant
from fit_erk_rna_response import background
import libsbml


def test_empirical_turnover_scales_birth_and_loss_and_preserves_unchanged_model():
    parent=background()
    assert kinetic_variant(parent,1.)==parent
    changed=libsbml.readSBMLFromString(kinetic_variant(parent,.8)).getModel()
    old=libsbml.readSBMLFromString(parent).getModel()
    changed_reactions=[r.getId() for r in changed.getListOfReactions()
                       if r.getKineticLaw().getFormula()!=old.getReaction(r.getId()).getKineticLaw().getFormula()]
    assert changed_reactions==['vTC100','vTCd100']
    assert changed.getParameter('flat_turnover_factor_MYC').getValue()==pytest.approx(.8)
    assert old.getSpecies('m_MYC').getCompartment()=='Cytoplasm'


def test_rejects_wrong_native_clearance_identity():
    with pytest.raises(ValueError,match='MYC RNA'):
        kinetic_variant(background().replace('id="k2961"','id="kChanged"'),.8)
