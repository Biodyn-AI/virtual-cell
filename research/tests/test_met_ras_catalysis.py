from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_met_ras_catalysis import catalytic_parameters
from fit_erk_rna_response import background

def test_four_distinct_molecular_ras_activation_reactions_are_selected_by_identity():
    rows=catalytic_parameters(background())
    assert {r['parameter'] for r in rows.values()}=={'k1265','k1266','k1352','k1353'}
    assert sorted(r['internalized'] for r in rows.values())==[False,False,True,True]
    assert all(r['reference_rate']>0 for r in rows.values())
    with pytest.raises(ValueError):
        catalytic_parameters(background().replace('id="vRP24_21"','id="foreign_activation"'))
