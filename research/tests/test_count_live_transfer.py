import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from count_live_transfer import history, local_rules, neighbors, event_metrics, candidates


def test_prefix_uses_last_real_visit_and_cannot_access_future():
    time = np.arange(0., 90., 2.)
    live = 50 * 2 ** (time / 24)
    cutoff = 37.
    before = history(time, live, live + 20, cutoff)
    live[time > cutoff] = 1e8
    after = history(time, live, np.where(time > cutoff, 0., live + 20), cutoff)
    assert before[0] == after[0] == 36.
    for x, y in zip(before[1:], after[1:]):
        np.testing.assert_array_equal(x, y)
    assert local_rules(before[1])["local24"] > .98


def test_compound_exclusion_and_background_holdout():
    rows = [dict(group="u", name="x"),dict(group="t1",name="x"),
            dict(group="t2",name="y"),dict(group="u",name="z")]
    assert candidates(rows, {"t1","t2"}, {"x"}) == [rows[-1]]


def test_neighbors_and_sharp_probability_are_valid_for_tied_features():
    x=np.ones((6,2)); y=np.array([1.,1.,-.6,-.8,.1,0.])
    med,p=neighbors(x,y,x[:1],np.array([0,0,1,1,0,0],bool))
    assert med[0] == pytest.approx(.05)
    assert p[0] == pytest.approx(2.5/7)
    assert event_metrics([.1,.9],[False,True])["brier"] == pytest.approx(.01)


def test_calibrated_classifier_handles_constant_feature_and_uses_only_donor_outcomes():
    from count_live_transfer_challenge import calibrated_logit
    x=np.ones((6,1)); y=np.array([0,0,0,1,1,0])
    p=calibrated_logit(x,y,np.array([[10.],[30.]]))
    np.testing.assert_allclose(p,[1/3,1/3],atol=1e-5)


def test_new_lab_slope_classifier_does_not_read_receiving_vehicle_or_future_counts():
    from count_live_transfer_external import slopes
    bank=[]
    for i in range(10):
        counts=(30*np.exp(np.arange(7)*(i-4)/40)).tolist()
        bank.append(dict(live=counts,event=i<4))
    target=dict(live=[42,43,40,38,36,35,33])
    first=dict(target,end=1)
    second=dict(target,end=5000)
    slopes(bank,[first,second])
    assert first["p"] == second["p"]
    assert 0 < first["p"]["three_slopes"] < 1


def test_mature_calibration_observes_only_completed_separate_doses_or_drugs():
    from count_live_transfer_calibration import mature
    target=dict(study="run",drug="A",dose=2.,origin=63.7)
    examples=[dict(study=study,drug=drug,dose=dose,end_clock=end)
              for study,drug,dose,end in [("run","A",2,60),("run","A",1,60),
                         ("run","B",2,63.7),("run","B",1,63.8),("other","B",2,50)]]
    assert mature(examples,target,False)==examples[1:3]
    assert mature(examples,target,True)==[examples[2]]
