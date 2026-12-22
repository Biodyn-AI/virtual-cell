"""Pure unit and amount transformation; no biological resimulation."""
from pathlib import Path
import runpy
import pytest


@pytest.fixture
def module():
    return runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/mcf10a_volume_sensitivity.py'))


def test_same_cytoplasmic_fraction_and_nM_pL_units(module):
    count=module['molecule_equivalents']
    assert count(1.,1.,.75)==pytest.approx(1e-21*.75*6.02214076e23)
    assert count(.000316248,3.07,.75)/count(.000316248,7.,.75)==pytest.approx(3.07/7.)


def test_amount_scaling_is_conditional_and_uses_total_volume_ratio(module):
    assert module['rescale_amount'](2.,7.,3.07)==pytest.approx(2.*3.07/7.)
    for args in [(1.,0.,3.),(1.,7.,-1.),(-1.,7.,3.)]:
        with pytest.raises(ValueError):module['rescale_amount'](*args)


def test_revised_meter_uses_its_own_named_unit_and_time_grid(module):
    names=['stock']*28+['protein_birth_meter'];units=['M']*28+['mol']
    record=dict(metabolic_state_names=names,metabolic_state_units=units,metabolic_times_minutes=[2880,1440])
    case=dict(metabolic_states=[[0.]*28+[2e-21],[0.]*28+[1e-21]])
    assert module['meter24'](record,case,True)==1e-21
    record['metabolic_state_units']=['M']*29
    with pytest.raises(ValueError):module['meter24'](record,case,True)
