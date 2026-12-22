from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))


def test_history_uses_only_visible_frames_since_birth_and_before_decision():
    from cdk2_exit_source import rolling, history
    signal=np.linspace(.3,1.8,95)
    at=61
    cutoff=at-30
    clean=history(rolling(signal,cutoff),at,cutoff)
    signal[:cutoff]=2.4
    signal[at+1:]=.1
    assert history(rolling(signal,cutoff),at,cutoff)==pytest.approx(clean)
    assert clean['cdk2']==pytest.approx(np.median(signal[at-4:at+1]))
    assert clean['prior_cdk2']==pytest.approx(np.median(signal[at-19:at-14]))


def test_rolling_treats_zero_as_unobserved_and_needs_three_frames():
    from cdk2_exit_source import rolling
    recent=rolling(np.array([0.,1.,np.nan,3.,2.,0.,0.,0.]),0)
    assert np.isnan(recent[:4]).all() and recent[4]==2 and recent[5]==2
    assert np.isnan(recent[-1])


def test_held_cell_with_earlier_exit_cannot_reenter_risk_set():
    from cdk2_exit_source import timed_rows
    cdk=np.full(207,1.2); apc=np.full(207,.2)
    rows=timed_rows("MEKi",21,-4.,None,9.2,cdk,apc,[4.4,10.4])
    assert [r['hour'] for r in rows]==[4.4]
    assert rows[0]['exit'] and rows[0]['resolved']


def test_average_precision_respects_tied_scores():
    from cdk2_exit_benchmark import precision
    assert precision(np.array([True,False,True]),np.ones(3))==pytest.approx(2/3)
    assert precision(np.array([True,True,False]),np.array([.9,.8,.1]))==pytest.approx(1.)


def test_competing_six_hour_probability_conditions_both_clocks():
    from phase_exit_landmark import conditional_race
    m=np.array([3.,9.,16.]);w=np.array([.25,.25,.5])
    e=np.array([2.,6.,12.]);q=np.array([.3,.3,.4])
    # At hour 4, only the last two mitosis and exit times remain possible.
    assert conditional_race(m,w,e,q,0.,4.)==pytest.approx(.3/.7)
    assert conditional_race(m,w,e,q,20.,10.) is None


def test_phase_run_uses_current_state_and_marks_left_censoring():
    from phase_exit_landmark import run_state
    assert run_state(np.array([True]*8),np.array([True]*8))==pytest.approx((1.4,1,1))
    assert run_state(np.array([False,False,True,True,True]),np.ones(5,dtype=bool))==pytest.approx((.4,1,0))


def test_sustained_drop_needs_prior_high_and_cannot_span_missing_frames():
    from terminal_exit_audit import first_drop
    p=np.full(90,.8)
    p[60:70]=[.5,.5,np.nan,.5,.5,np.nan,.5,.5,.5,.5]
    assert first_drop(p,0,5,True) is None
    p[70]=.55
    assert first_drop(p,0,5,True)==pytest.approx(1.2)
    assert first_drop(np.full(100,.4),0,5,True) is None


def test_by_end_prediction_matches_the_held_fold_and_rejects_out_of_cohort_inputs():
    from terminal_exit_audit import matrix,predict_recorded_exit
    from scipy.special import expit
    r=dict(cdk2=.85,hour=8.6,age=12.6,active=True)
    x=matrix([r],"level",True)
    beta=np.linspace(-.12,.03,x.shape[1])
    fits={"MEKi":{"mixed":True,"current_only":{"level":beta.tolist()}}}
    assert predict_recorded_exit(fits,"MEKi",8.6,12.6,.85)["exit_probability"]==pytest.approx(expit(x@beta)[0])
    for h,age,cdk in [(8.6,6,.85),(8.6,22,.85),(18,24,.85),(8.6,12.6,float("nan")),(8.6,12.6,0)]:
        with pytest.raises(ValueError):
            predict_recorded_exit(fits,"MEKi",h,age,cdk)


def test_known_preterminal_endpoint_excludes_terminal_and_unassigned():
    from terminal_exit_audit import early_resolved
    rows=[{"terminal_class":s} for s in ("mitosis","terminal","preterminal","unassigned")]
    assert early_resolved(rows)==[rows[0],rows[2]]


def test_current_only_enrollment_needs_no_earlier_reporter_or_apc():
    from terminal_exit_audit import current_rows
    cdk=np.full(207,np.nan)
    i=round((12+8.6)*5)
    cdk[i-3:i+1]=[.5,.9,1.1,.7]
    records=current_rows("MEKi",23,-4.,None,29.2,cdk,"terminal",(8.6,))
    assert len(records)==1 and records[0]["cdk2"]==pytest.approx(.8)
    assert current_rows("MEKi",23,-4.,8.6,None,cdk,"mitosis",(8.6,))==[]
    cdk[i]=np.nan
    assert current_rows("MEKi",23,-4.,None,None,cdk,"unassigned",(8.6,))==[]


def test_native_timer_requires_an_observed_phase_origin_at_treatment():
    from phase_exit_landmark import timer_input
    def timer(age,hour):
        assert age==2 and hour==3.6
        return .04
    assert timer_input((2.,1,0),3.6,timer)==[.04,0]
    assert timer_input((0.,0,0),3.6,timer)==[0.,1]
    assert timer_input((2.,1,1),3.6,timer)==[0.,1]
    assert timer_input((2.,1,0),3.6,lambda age,hour:None)==[0.,1]
