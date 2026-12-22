import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))


def test_threshold_follows_constant_activity_clock_and_stops_when_signal_stops():
    from reentry_recruitment import activity_time, gamma_cdf
    times = np.arange(0,10.5,.5)
    np.testing.assert_allclose(activity_time(times,np.ones(len(times))),times)
    off = np.zeros(len(times))
    assert not np.any(gamma_cdf(activity_time(times,off),4,5))
    y = np.r_[np.ones(6),np.zeros(len(times)-6)]
    assert np.ptp(activity_time(times,y)[7:]) == 0


def test_renewal_counts_daughters_and_changes_denominator():
    from reentry_recruitment import phase_percentages
    # At t=2 every founder enters S; S spans [2,5), G2 [5,7), M [7,8).
    # At t=8 the population doubles and daughters start G1 for two hours.
    time = np.arange(15,dtype=float)
    cumulative = (time>=2).astype(float)
    stages = np.array([[2.,3.,2.,1.]])
    r = phase_percentages(time,cumulative,stages)
    assert r['S'][4] == pytest.approx(100)
    assert r['G2M'][5] == pytest.approx(100)
    assert r['M'][7] == pytest.approx(100)
    assert r['population_fold'][8] == pytest.approx(2.)
    assert r['S'][10] == pytest.approx(100)
    np.testing.assert_allclose(r['S']+r['G2M']+r['G1'],100)


def test_fraction_retaining_quiescence_reduces_population_growth():
    from reentry_recruitment import phase_percentages
    time=np.arange(12,dtype=float)
    r=phase_percentages(time,.5*(time>=2),np.array([[2.,3.,2.,1.]]))
    assert r['population_fold'][8] == pytest.approx(1.5)
    assert r['cumulative_label'][10] == pytest.approx(100*2/3)
