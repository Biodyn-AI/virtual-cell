from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from competitive_perturb_score import attenuate, probe_symbol, relative_occupancy
from competitive_perturb_source import plate_controls


def test_unique_transcript_cluster_assignment():
    assert probe_symbol('NM1 // RB1 // desc /// NM2 // RB1 // other')=='RB1'
    assert probe_symbol('NM1 // RB1 // desc /// NM2 // MYC // other') is None
    assert probe_symbol('---') is None


def test_occupancy_changes_abundance_and_agrees_at_reference():
    assert relative_occupancy(.5,.5,.1)==pytest.approx(1.)
    assert relative_occupancy(.05,.5,.1)==pytest.approx(.4)
    assert attenuate(-1.,.5)==pytest.approx(np.log2(.75))
    assert attenuate(1.,1.)==pytest.approx(1.)


def test_control_selection_spreads_across_plates_and_is_stable():
    assert plate_controls([0,1,2,3,4],['a','a','c','b','d'],['z','a','b','c','d'],3)==[1,2,4]


def test_effective_concentration_and_interpolation():
    from competitive_perturb_donor import effective_concentration, donor_response, forecast_gene
    doses={'0.3':{'6':-.2,'24':-.5},'3':{'6':-.6,'24':-1.4}}
    known_ratio=relative_occupancy(.3,3.,.7)
    assert effective_concentration([known_ratio,known_ratio],[1.,1.])==pytest.approx(.7)
    assert donor_response(doses,.3,0)==0
    assert donor_response(doses,.3,15)==pytest.approx(-.35)
    assert donor_response(doses,3.,96)==pytest.approx(-1.4)
    assert forecast_gene(-.5,None,1.,24,.7)['blend']==pytest.approx(-.5*relative_occupancy(1.,.5,.7))


def test_shared_panel_keeps_identical_landmarks_and_robustness_is_paired():
    from competitive_perturb_challenge import common_panel, paired_robustness
    observed={'a':1.,'b':2.,'c':10.}
    methods={'baseline':{'a':0.,'b':0.,'c':0.},'model':{'a':1.,'b':2.}}
    genes,summary=common_panel(observed,methods)
    assert genes==['a','b']
    assert summary['baseline']['mae']==1.5 and summary['model']['mae']==0
    paired=paired_robustness(genes,observed,{'a':[1.,1.],'b':[2.,2.]},methods,{'a':0,'b':1},'baseline')
    assert paired['model']['leave_one_each_arm']==[-1.5,-1.5]
    assert paired['baseline']['module_percentiles']==[0.,0.]


def test_time_matched_prior_is_scaled_to_requested_concentration():
    from competitive_perturb_day5 import late_donor
    adjusted,blend=late_donor(-.2,-1.,.5,.1)
    assert adjusted==pytest.approx(-relative_occupancy(.5,1.,.1))
    assert blend==pytest.approx((adjusted-.2)/2)
