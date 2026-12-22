from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_lincs_mek_challenge import panels_and_windows


def test_windows_include_every_treatment_dose_and_the_registered_omission():
    d={'hours':[3,24],'doses_uM':[.04,.37,10.],'native_genes':['G','H'],'persistent':['H']}
    panels,windows=panels_and_windows(d,'PD0325901')
    assert panels['persistent']==['H'] and len(windows['all'])==6
    assert windows['24h_0.37uM']==[(24,.37)]
    assert (24,.37) not in windows['omit_exposed'] and len(windows['omit_exposed'])==5
    assert 'omit_exposed' not in panels_and_windows(d,'selumetinib')[1]
    with pytest.raises(ValueError):
        panels_and_windows(d,'other')
