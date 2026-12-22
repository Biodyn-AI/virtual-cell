import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rb_rebound_landmark import color_estimates


def test_ordered_boundary_and_unclassified_bounds():
    ids = np.array([[0,0], [0,0], [0,-1], [-1,1], [1,1], [1,1]])
    score = color_estimates(ids)
    assert score['fill'] == pytest.approx(.5)
    assert score['low'] <= score['ordered'] <= score['high']
    assert score['coverage'] == pytest.approx(10/12)
    assert color_estimates(np.zeros((4, 2),int))['ordered'] == 0.
    assert color_estimates(np.ones((4, 2),int))['ordered'] == 1.
    with pytest.raises(ValueError):
        color_estimates(np.full((4,2),-1))
