from datetime import datetime, timedelta
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_selects_measured_clock_even_with_subminute_acquisition_jitter():
    from lfct_acquisition_clocks import clock_indices

    start = datetime(2025, 7, 2, 10)
    times = {n+1: start + timedelta(minutes=n*15, seconds=n%6) for n in range(200)}
    assert clock_indices(times) == [1,97,193]


def test_requires_real_coverage_of_48_hours():
    from lfct_acquisition_clocks import clock_indices
    import pytest

    start = datetime(2025, 7, 2, 10)
    with pytest.raises(ValueError, match="48"):
        clock_indices({n+1: start + timedelta(minutes=n*15) for n in range(120)})
