from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from score_myc_control_chase import blue_point


def test_colored_point_center_excludes_red_and_tracks_pixel_uncertainty():
    pixels=np.zeros((25,30,3),dtype=np.uint8)+255
    pixels[12:15,8:11]=[30,45,210]
    pixels[8:10,8:11]=[230,20,20]
    assert blue_point(pixels,9,13,4)==pytest.approx(13.)
    with pytest.raises(ValueError):
        blue_point(pixels,19,9,3)
