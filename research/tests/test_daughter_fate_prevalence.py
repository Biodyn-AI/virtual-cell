from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from daughter_fate_prevalence import constant_brier, references


def test_constant_loss_is_exact_average_one_hot_brier():
    actual=[.5,.25,.25,0]
    forecast=[.3,.4,.2,.1]
    expected=sum(sum((int(y==i)-p)**2 for i,p in enumerate(forecast)) for y in [0,0,1,2])/4
    assert constant_brier(actual,forecast)['joint']==pytest.approx(expected)


def test_receiver_exclusion_and_interpolation_do_not_use_its_event_fraction():
    def rows(before,after):
        return [dict(hour=h,fates=[before if h==0 else after]*4) for h in (0,6,12,18)]
    donors={'MEKi':rows(3,3),'withdrawal':rows(0,1),'DMSO':rows(2,2)}
    pred=references(donors,'MEKi',6,3)
    assert pred['matched_treatment_class_clock']==pytest.approx([.5,.5,0,0])
    assert pred['donor_clock']==pytest.approx([.25,.25,.5,0])
