from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forecast_hillis_myc import denominator_sensitivity


def test_all_four_physical_mock_clocks_remain_distinct():
    values = denominator_sensitivity([1., 1.2, 2., 3.], [1., .8, 1.6, 2.])
    assert values == {"0": 2., "5": 2.5, "1440": 1.25, "2880": 1.}
    with pytest.raises(ValueError):
        denominator_sensitivity([1.], [1.])
