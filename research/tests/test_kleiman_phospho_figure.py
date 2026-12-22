import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_kleiman_phospho_figure import locate_marker,marker_template


@pytest.mark.parametrize('shape',['square','triangle','diamond'])
def test_marker_centers_survive_connecting_lines_and_error_bars(shape):
    y,x=38,31
    mask=np.zeros((82,92),bool)
    stamp=marker_template(shape,8)
    mask[y-8:y+9,x-8:x+9]|=stamp
    mask[y,x-30:x+58]=True
    mask[y-18:y+19,x]=True
    center=locate_marker(mask,x+1,shape,8)
    np.testing.assert_allclose(center[:2],[x,y],atol=.75)
    assert center[2]>=.97


def test_absent_marker_is_rejected():
    with pytest.raises(ValueError):
        locate_marker(np.zeros((80,90),bool),30,'square',8)
