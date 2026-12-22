from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def test_half_hour_law_stops_after_first_event():
    from lfct_spatial_transfer import combine
    div, end = combine(np.array([.1]),np.array([.2]),np.array([.2]),np.array([.1]))
    assert div[0] == pytest.approx(.24)
    assert end[0] == pytest.approx(.27)


def test_header_requires_physical_centimetre_units_and_equal_axes():
    from lfct_spatial_transfer import pixel_size
    assert pixel_size({296:3,282:10000,283:10000}) == pytest.approx(1)
    with pytest.raises(ValueError):
        pixel_size({296:1,282:1,283:1})
