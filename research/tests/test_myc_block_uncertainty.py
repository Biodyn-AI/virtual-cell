from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from review_myc_block_uncertainty import block_contrasts


def test_technical_blocks_remain_nested_under_biological_cultures():
    arms={'PBS':['control1','control2'],'EGF':['treated1','treated2']}
    libraries={w:{f'block{i}':i*(2. if w.startswith('treated') else 1.) for i in range(1,9)} for group in arms.values() for w in group}
    scored=block_contrasts(libraries,arms)
    assert scored['per_block_fold']==[2.]*8 and scored['leave_one_block_fold']==[2.]*8
    assert scored['technical_average_fold']==2.
    del libraries['control1']['block1']
    with pytest.raises(ValueError):
        block_contrasts(libraries,arms)
