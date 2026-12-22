from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_myc_timing_bound import maximum_duration


def test_one_half_life_accumulates_half_the_sustained_translation_input_from_zero():
    assert maximum_duration(2.,1.,10.)==pytest.approx(10.)
    assert maximum_duration(1.,1.,10.) is None
    with pytest.raises(ValueError):
        maximum_duration(2.,1.,0.)
