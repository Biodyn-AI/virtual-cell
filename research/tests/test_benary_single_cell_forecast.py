from pathlib import Path
import sys

import libsbml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_benary_single_cell import kinase_targets
from fit_erk_rna_response import background


def test_kinase_selection_preserves_dissociation_and_baseline_lipid_turnover():
    model=libsbml.readSBMLFromString(background()).getModel()
    identified=kinase_targets(model)
    assert set(identified['MEK'])=={'vP35','vP38'}
    assert len(identified['PI3K'])==58
    assert len(identified['PI3K_basal'])==59
    assert 'vRP29_1' not in identified['PI3K'] and 'vP184' not in identified['PI3K_basal']
