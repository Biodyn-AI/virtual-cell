import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repeat_turnover_transfer37_run import native_runtime


def test_mac_public_fits_avoid_the_openmp_thread_failure_from_historical_replay():
    assert native_runtime("darwin", "tabicl")["OMP_THREAD_LIMIT"] == "1"
    assert native_runtime("darwin", "kumo_large")["OMP_WAIT_POLICY"] == "PASSIVE"
    assert native_runtime("linux", "tabicl") == {}
    assert native_runtime("darwin", "classical") == {}
