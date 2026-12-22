from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))


def test_two_route_dose_transport_has_finite_zero_activity_boundary():
    from forecast_alpelisib_basal_pip3 import residual
    assert residual(0.,0.)==1.
    assert residual(1.11,0.)==0.
    assert residual(1.,.32)==pytest.approx(.32)
    assert residual(1.11,.32)<.32
    with pytest.raises(ValueError): residual(1.,-.1)


def test_paired_stock_ratios_keep_basal_information_separate():
    from forecast_alpelisib_basal_pip3 import arm_ratios
    r=arm_ratios({'mock':2.,'EGF':10.},{'mock':3.,'EGF':4.})
    assert r=={'mock_ratio':1.5,'EGF_ratio':.4,'stimulus_excess':.125}


def test_blot_readback_respects_loading_and_physically_distinct_rows():
    from score_alpelisib_basal_s473 import read_arms, summarize
    mock={'D2':'AKT-473','E2':'BCOP','I2':'AKT-473'}
    for group,first,treatment,stimulus,signals in (
        ('D-0',3,'0.1% DMSO','Mock',[1,1,1]),('B-0',9,'1μΜ BYL719','Mock',[1,1,1]),
        ('D-1',12,'0.1% DMSO','EGF',[3,3,3]),('B-1',18,'1μΜ BYL719','EGF',[2,2,2])):
        for i,signal in enumerate(signals,first):
            for c,v in zip('ABDEI',(f'{treatment} - {stimulus} 1min',group,i*signal,i,100*signal)):
                mock[f'{c}{i}']=v
    groups=read_arms(mock)
    norm=summarize(groups,'loading_normalized')
    assert norm['all_rows']==pytest.approx({'mock_ratio':1.,'EGF_ratio':2/3,'stimulus_excess':.5})
    assert len(norm['leave_one_from_each_arm'])==81
    mock['B3']='B-0'
    with pytest.raises(ValueError):read_arms(mock)


def test_leaveouts_report_unresolved_vehicle_stimulation():
    from score_alpelisib_basal_s473 import summarize
    groups={g:[{'row':k,'x':v} for k,v in enumerate(vals)] for g,vals in
            [('D-0',[1.,1.,1.]),('D-1',[.5,.5,4.]),('B-0',[1.,1.,1.]),('B-1',[1.,1.,1.])]}
    x=summarize(groups,'x')
    assert x['n_unresolved']==27
    assert len(x['leave_one_from_each_arm'])==54
