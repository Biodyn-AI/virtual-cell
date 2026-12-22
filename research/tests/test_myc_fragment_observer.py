import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_myc_fragment_observer import transfer


def test_recovers_fixed_preference_and_predicts_other_clock():
    intact={'p1':1.,'e1':1.15,'p24':1.2,'e24':.96}
    upper={'p1':1.,'e1':1.10,'p24':.9,'e24':.99}
    k=.4
    fold=lambda e,p:(upper[e]-k*intact[e])/(upper[p]-k*intact[p])
    fit=transfer(upper,intact,fold('e24','p24'))
    assert fit['feasible'] and fit['k']==pytest.approx(k)
    assert fit['predicted_early']==pytest.approx(fold('e1','p1'))
    assert fit['min_fragment_sensitivity']==pytest.approx(.75/(.75-k))


def test_equal_profiles_cannot_explain_a_distinct_late_measurement():
    same={'p1':1.,'e1':2.,'p24':1.,'e24':.8}
    assert not transfer(same,same,1.5)['feasible']
