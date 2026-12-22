import io
from pathlib import Path
import runpy

import pytest

mod=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/score_dusp6_hgf.py'))


def test_quarantine_5nm_and_preserve_single_control():
    assert mod['groups'](24,False)==([4614844,4614845],[4614868,4614869])
    assert mod['groups'](48,False)==([4614848],[4614871,4614872])
    assert mod['groups'](48,True)==([4614847,4614848,4614849],[4614871,4614872,4614873])


def test_phospho_row_and_treatment_pairing():
    cols=['antibody','other']+[f'{c}_{h}' for c in ('PBS','HGF') for h in reversed(mod['HOURS'])]
    row=','.join([mod['TARGET'],'not_parsed',*['1']*5,*map(str,(1,2,3,4,5))])
    text=','.join(cols)+'\n'+row+'\n'
    assert mod['rppa_contrasts'](io.StringIO(text))==[4.,3.,2.,1.,0.]
    with pytest.raises(ValueError):
        mod['rppa_contrasts'](io.StringIO(text+row+'\n'))


def test_score_relative_to_null():
    r=mod['compare']([2.,.5],[1.,.25])
    assert r['mae_log2']==1 and r['null_mae_log2']==1
    assert r['observed_log2']==[1.,-1.]
