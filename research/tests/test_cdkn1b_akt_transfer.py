from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_saturating_foxo_blend_keeps_growth_reference_and_limits_gain():
    from forecast_cdkn1b_akt import promoter_multiplier
    assert promoter_multiplier(1.4,1.4,1.)==1
    assert promoter_multiplier(100000.,1.4,1.)==pytest.approx(2.)
    assert promoter_multiplier(0,1.4,.7)==pytest.approx(.3)
    with pytest.raises(ValueError):
        promoter_multiplier(2,1.4,1.1)


def test_paired_stimulus_auc_uses_each_arms_control_and_physical_clock():
    from forecast_cdkn1b_akt import excess_area
    assert excess_area([0,15,30,60],[1,2,4,2],[1,1,1,1])==pytest.approx(97.5)


def test_nuclear_fraction_uses_volume_and_intensity_ratio():
    from score_cdkn1b_mk2206_wells import nuclear_fraction
    assert nuclear_fraction(0.,3.)==.25
    assert nuclear_fraction(-1.,3.)==pytest.approx(1/1.3)


def test_late_synthesis_bound_recovers_exact_known_constant_source_ratio():
    from review_cdkn1b_late_demand import late_input_ratio
    # Over one half-life, one half of the initial molecules survives; new molecules make the other half.
    assert late_input_ratio(2.,3.,1.,1.,1/2)==pytest.approx(4.)
    with pytest.raises(ValueError):
        late_input_ratio(2.,3.,3.,1.,.5)
