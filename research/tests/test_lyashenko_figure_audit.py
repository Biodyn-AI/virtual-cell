from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_two_overplotted_error_bars_do_not_bias_incident_line_intercepts():
    from audit_lyashenko_figure import recover_curve
    frame=np.full((591,760,3),255,dtype=np.uint8)
    centers=[82,146,210]
    for x in range(82,211):
        red=int(round(50+.5*(x-82)));blue=int(round(50+.25*(x-82)))
        frame[red-1:red+2,x]=(240,0,0)
        frame[blue-1:blue+2,x]=(0,0,220)
    frame[35:66,82]=(0,0,220)
    frame[40:61,82]=(240,0,0)
    curve=recover_curve(frame,'HGF','E',centers)
    assert [p['pixel_y'] for p in curve]==pytest.approx([50,66,82],abs=.6)
    assert curve[1]['adjacent_line_disagreement_px']<1
    assert curve[0]['supplied_graphical_sd'] is None


def test_recovery_rejects_missing_segments_instead_of_bridging_them():
    from audit_lyashenko_figure import recover_curve
    frame=np.full((591,760,3),255,dtype=np.uint8)
    with pytest.raises(ValueError,match='coloured'):
        recover_curve(frame,'HGF','E',[82,146])
