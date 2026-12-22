from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from forecast_ram_nuclear_myc import parse_treatment, timing


def test_distinct_fixation_anchored_treatments():
    assert parse_treatment('EGF10ng/mlPD 2 h before fix100nM')==(10.,16.,2.)
    assert parse_treatment('Imaging MediaPD 1h before fix100nM')==(0.,16.,1.)
    assert parse_treatment('EGF 1.5h before fix0.03164ng/ml')==(.03164,1.5,0.)
    assert parse_treatment('Imaging Media')==(0.,16.,0.)
    assert parse_treatment('PD100nM') is None
    with pytest.raises(ValueError):
        parse_treatment('EGF10ng/mlPD 3 h before fix100nM')


def test_clock_keeps_total_media_withdrawal_fixed_across_delayed_egf():
    assert timing(16,2,16)==(240,840,120)
    assert timing(1.5,0,16)==(1110,90,0)
    assert timing(16,2,15.9)==pytest.approx((246,834,120))


def test_equal_well_weight_and_reference_by_same_day_dose():
    from score_ram_nuclear_myc import contrasts
    # One small control well and one crowded control well each get one vote.
    wells={(1,1,'EGF10ng/ml'):{'cMyc':2},(1,2,'EGF10ng/ml'):{'cMyc':6},
           (1,3,'EGF10ng/mlPD 1h before fix100nM'):{'cMyc':1},
           (1,4,'Imaging Media'):{'cMyc':2},
           (2,3,'EGF10ng/ml'):{'cMyc':100},(2,4,'Imaging Media'):{'cMyc':100}}
    rows=contrasts(wells,'cMyc')
    assert rows[(10.,16.,1.)]=={1:-2.}
    assert rows[(10.,16.,0.)]=={1:1.,2:0.}


def test_model_extinction_keeps_direction_without_inventing_fold():
    from score_ram_nuclear_myc import model_contrast
    assert model_contrast(1e-18,.01,'ppERKnuc')==(-1,None)
    assert model_contrast(1e-19,1e-18,'ppERKnuc')==(None,None)
    assert model_contrast(2,4,'cMyc')==(-1,-1.)


def test_posthoc_pairs_require_same_day_dose_and_compare_both_nuclear_channels():
    from review_ram_nuclear_recovery import paired_recovery
    rows=[]
    for p,values in [('cMyc',[-2.,-1.]),('ppERKnuc',[-1.,-1.5])]:
        for h,x in zip([2.,4.],values):
            rows.append(dict(arm='full',pool=p,clock=16.,ng_ml=10.,pd_h=h,residual=.1,days={'1':x}))
    out=paired_recovery(rows)
    assert out['n']==1 and out['MYC_recovers_without_pERK_recovery']==1
    assert out['pairs'][0]['cMyc']==1. and out['pairs'][0]['ppERKnuc']==-.5
