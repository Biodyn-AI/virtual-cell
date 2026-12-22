import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pancrispr_paired_model import permitted_controls


def test_control_filter_checks_donor_model_and_screen_before_any_numeric_request():
    controls=[{'ScreenID':'ok','ModelID':'M1','PatientID':'P1'},
              {'ScreenID':'held','ModelID':'M2','PatientID':'P2'},
              {'ScreenID':'alias','ModelID':'M3','PatientID':'PX'}]
    actual=permitted_controls(controls,{'P1','P2','PX'},{'P2'},{'M3'},{'held'})
    assert [row['ScreenID'] for row in actual]==['ok']
    with pytest.raises(ValueError,match='held screen'):
        permitted_controls(controls,{'P1','P2','PX'},set(),set(),{'ok'})


def test_swap_preserves_order_and_rejects_an_unknown_library():
    from pancrispr_paired_model import opposite_library
    assert opposite_library(['Humagne-CD','Avana','Avana']).tolist()==['Avana','Humagne-CD','Humagne-CD']
    with pytest.raises(ValueError,match='Unknown receiving library'):
        opposite_library(['Calabrese'])
