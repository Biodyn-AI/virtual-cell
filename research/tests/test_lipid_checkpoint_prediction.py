from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_lipid_checkpoint_rna import log_ratio


def test_checkpoint_compares_same_clock_vehicle_not_pre_release_stock():
    assert log_ratio([1,2,3],[1,4,12])==pytest.approx([0,-1,-2])
    with pytest.raises(ValueError):
        log_ratio([1,2],[1,0])
