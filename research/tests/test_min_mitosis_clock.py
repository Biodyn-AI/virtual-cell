from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


def fake(start,end,birth,split,mother,children):
    raw=np.full((121,3),np.nan)
    raw[start-1:end,:]=1.
    return SimpleNamespace(trace_start=start,trace_end=end,first_mito=birth,last_mito=split,mother=mother,
                           daughter=np.array(children),raw=raw)


def test_adjacency_and_future_disappearance_are_separate():
    from min_mitosis_source import characterized_movie
    tracks=[fake(1,5,0,6,0,[2,3]),fake(6,40,6,41,1,[4,5]),fake(6,38,6,0,1,[]),
            fake(41,121,41,0,2,[]),fake(41,121,41,0,2,[])]
    grouped=characterized_movie(tracks, "example")
    age_six=[r for r in grouped["rows"] if r["age"]==6 and r["birth"]==6]
    assert [(r["split"],r["resolved"]) for r in age_six]==[(True,True),(False,False)]
    assert grouped["known_births"]==4
    assert any(r["mother_hours"]==7 for r in grouped["rows"])
    tracks[-1].first_mito=42
    changed=characterized_movie(tracks,"example")
    assert changed["known_births"]==2
    assert not any(r["split"] for r in changed["rows"])


def test_manual_tree_only_has_risk_times_in_completed_intervals():
    from min_mitosis_source import manual_table
    tree=np.zeros((1,16));tree[0,[0,1,2,3,6,9]]=[1,1,51,105,135,72]
    x=manual_table(tree,"WT")
    assert sorted(x['completed_hours'])==pytest.approx(sorted([10.,10.8,16.8,14.2]))
    assert all(r["resolved"] for r in x["rows"])
    assert all(r["mother_hours"]==10 for r in x["rows"] if r["birth"]==51)


def test_renewal_deterministic_clock_and_finite_observation_bias():
    from hms_mitosis_clock import cycle_distribution
    fixed=cycle_distribution([16]*20,48,"complete")
    assert fixed["rate"]==pytest.approx(np.log(2)/16)
    for adjustment in ("uniform_births","growing_births"):
        assert cycle_distribution([12,20,30],48,adjustment)["rate"] < cycle_distribution([12,20,30],48,"complete")["rate"]


def test_cumulative_incidence_keeps_unresolved_losses_separate():
    from hms_mitosis_clock import lifetime_law
    values=lifetime_law([1.,1.,2.,3.],["division","loss","division","censored"],competing=True)
    assert values["event_mass"]==pytest.approx([.25,.25])
    assert values["tail"]==pytest.approx(.5)


def test_unrecorded_manual_parent_yields_no_cycle_duration():
    from min_mitosis_source import manual_table
    tree=np.zeros((1,16))
    tree[0,[0,1,2,15]]=[17,2,30,116]
    summary=manual_table(tree,"example")
    assert summary["completed_hours"]==[5.6]
    assert len(summary["unusable_links"])==1


def test_reporter_summary_cannot_see_cells_future_or_prebirth_frames():
    from min_mitosis_source import cdk2_at
    trace=np.r_[np.ones(7)*20,np.ones(5)*.6,np.ones(10)*8]
    assert cdk2_at(trace,8,12)==pytest.approx(.6)
    assert cdk2_at(trace,11,12) is None


def test_manual_blank_ids_preserve_separately_recorded_tree_rows():
    from min_mitosis_source import manual_table
    tree=np.zeros((3,16))
    tree[:,1]=1
    tree[:,2]=[51,65,71]
    tree[0,0]=1
    parsed=manual_table(tree,"WT")
    assert parsed["missing_lineage_ids"]==2
    assert len({r["family"] for r in parsed["rows"]})==3


def test_exhausted_ages_report_matched_support_and_neutral_fallback():
    from hms_mitosis_clock import supported_forecasts
    rows=[{"age":6},{"age":12}]
    law={"times":[12],"event_mass":[1.],"all_times":[12],"survival":[0.]}
    predictions,missing=supported_forecasts(law,rows)
    assert missing==[12]
    assert list(predictions)==[1.,.5]
