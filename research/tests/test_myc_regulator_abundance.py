from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_myc_regulator_abundance import clearance_range


def test_fixed_positive_parallel_clearance_cannot_exceed_largest_supported_component_fold():
    out=clearance_range({'a':1.2,'b':.7},1.4,.8)
    assert out['range']==[.7,1.2] and out['attainable'] is False
    assert out['required_fold']==pytest.approx(1.75)
    assert clearance_range({'a':1.8},1.4,.8)['attainable']
    with pytest.raises(ValueError):
        clearance_range({'a':-1},1.4,.8)
