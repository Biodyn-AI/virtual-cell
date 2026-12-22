from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from fit_palbo_rna_synthesis import serial_fraction,estimate_factor


def test_equal_time_constants_and_analytic_limit():
    from math import exp,log
    assert serial_fraction(8,8*log(2))==pytest.approx(1-2/exp(1))
    assert serial_fraction(0,3)==0
    assert serial_fraction(1000,3)==pytest.approx(1.)


def test_three_cultures_agree_or_default():
    from math import log2
    h=2.
    trends={r:{t:log2(1+(.25-1)*serial_fraction(t,h)) for t in (9,12,15)} for r in (1,2,3)}
    assert estimate_factor(trends,h)['shrunk']==pytest.approx(.5)
    trends[2]={t:-v for t,v in trends[2].items()}
    assert estimate_factor(trends,h)['full']==1.
