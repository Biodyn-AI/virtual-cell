from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_kleiman_increment_transfer import increments


def test_baseline_subtraction_preserves_signed_below_baseline_signals():
    stimulation={'ordinate':[2.,4.,6.],'minutes_from_EGF':[0.,4.,10.]}
    measurements={'ordinate':[6.,3.,1.]}
    summary=increments(stimulation,2,measurements,[1.,.5,0.])
    assert summary['observed']==[1.,.25,-.25]
    assert summary['mae']==pytest.approx(.25)
    assert summary['constant_mae']==pytest.approx(1.)


def test_shared_drug_start_is_required():
    with pytest.raises(ValueError):
        increments({'ordinate':[.2,.85],'minutes_from_EGF':[0.,10.]},1,{'ordinate':[.8,.4]},[1.,0.])
