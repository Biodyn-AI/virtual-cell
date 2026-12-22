import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from competitive_cycle import crossing, shape_clock, interpolate_crossings


def test_first_ascending_crossing_uses_time_units_and_never_returns_last_for_missing():
    assert crossing([0,2,4],[0,.2,.1],.15)==pytest.approx(1.5)
    with pytest.raises(ValueError):
        crossing([0,2,4],[0,.2,.1],1.)


def test_common_readout_crosses_earlier_at_higher_signal():
    ages=np.array([0.,2.,4.])
    curves=np.array([[0.,.3,.6],[0.,.2,.4],[0.,.1,.2]])
    times=interpolate_crossings(ages,curves,.18)
    np.testing.assert_allclose(times,[1.2,1.8,3.6])


def test_flat_signal_has_no_artificial_concentration_effect():
    clock=shape_clock([-.2,0,.2],[3,3,3],[5,6,7])
    assert clock==pytest.approx((6.,0.))


def test_no_sample_sizes_or_future_times_enter_personal_forecast():
    from competitive_cycle_score import forecasts
    training={'rank':[.1,.3,.5,.7,.9], 'g1':[8,7,6,5,4], 'division':[16,15,14,13,12],
              'relative_mass':[.8,.9,1,1.1,1.2], 'median_post_g1':8.,'clocks':{}}
    pred=forecasts(training,[.25,.75])
    assert pred['g1']['median'].tolist()==[6.,6.]
    assert pred['mitosis']['rank_linear_direct']==pytest.approx([15.25,12.75])


def test_doubled_genome_and_size_cancel_for_mass_per_genome_clock():
    from competitive_cycle_ploidy import log_design
    first = log_design(np.array([80.,100.]), np.ones(2), 'mass_per_genome')
    doubled = log_design(np.array([160.,200.]), np.full(2,2.), 'mass_per_genome')
    np.testing.assert_allclose(first,doubled)


def test_group_prediction_scores_mean_duration_before_taking_ratio():
    from competitive_cycle_ploidy import ratio_of_means
    assert ratio_of_means([1.,9.],[2.,9.]) == pytest.approx(1.1)


def test_growth_features_end_at_landmark_and_reject_missing_frames():
    from competitive_cycle_early_growth import prefix
    import numpy as np
    frames=np.arange(20)
    area=100.+frames*10.
    original=prefix(frames,area)
    assert original == pytest.approx([np.log(145.),np.log(205./145.)])
    area[13:]=1.e9
    assert prefix(frames,area) == pytest.approx(original)
    assert prefix(np.delete(frames,12),np.delete(area,12)) is None


def test_petab_observable_respects_repeated_stoichiometric_term():
    from competitive_cycle_lang import observable
    expr='offset + scale * (x +  x + y)'
    params={'offset':1.,'scale':2.}
    signal=observable(expr,params,{'x':np.array([1.,2.]), 'y':np.array([3.,4.])})
    np.testing.assert_allclose(signal,[11.,17.])
