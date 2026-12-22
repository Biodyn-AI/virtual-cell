from repeat_hspc_sister_source import division_landmark, paris_family, yale_family


def test_future_sister_changes_never_change_issued_features():
    earlier = (20.0, True, 2.0)
    near = division_landmark(7, earlier, (23, True, 1))
    distant = division_landmark(7, earlier, (38, True, 1))
    short = division_landmark(7, earlier, (23, False, 1))
    assert near[:2] == distant[:2] == short[:2]
    assert near[1]["age"] == 13
    assert near[2]["wait"] == short[2]["wait"] == 3
    assert near[2]["event"] and not short[2]["event"]


def test_simultaneous_events_loss_before_decision_and_undefined_event():
    assert division_landmark(7, (18, True, 1), (18, True, 1))[0] == "both_already_divided"
    assert division_landmark(7, (18, True, 1), (17, False, 1))[0] == "other_record_ended"
    assert division_landmark(7, (17, False, 1), (19, False, 1))[0] == "no_first_sister_division"


def test_paris_administrative_cutoff_is_not_a_recorded_split():
    row = {"C": 20, "D": 44, "E": 96}
    status, issued, target = paris_family(row, 96)
    assert status == "issued" and issued["age"] == 24
    assert target == {"event": False, "wait": 52.0, "at_cutoff": True}
    assert paris_family(row, 96, cutoff_as_event=True)[2]["event"]


def yrow(generation, start, end, start_h, end_h, children=False):
    return {"D": generation, "P": start, "Q": end, "AM": start_h, "AN": end_h,
            "BK": int(children), "BU": int(children)}


def test_yale_requires_a_witnessed_split_and_keeps_censored_sister():
    rows = [yrow(1, 1, 7, 24, 36), yrow(2, 8, 15, 38, 52, True),
            yrow(2, 8, 22, 38, 60), yrow(3, 16, 25, 54, 61),
            yrow(3, 16, 24, 54, 60)]
    status, early, target = yale_family(rows)
    assert status == "issued" and early["decision_hour"] == 54
    assert target["wait"] == 6 and not target["event"]
    assert yale_family(rows[:-1])[0] == "no_first_sister_division"


def test_unusable_future_clock_does_not_remove_a_yale_risk_set_member():
    rows = [yrow(1, 1, 7, 24, 36), yrow(2, 8, 15, 38, 52, True),
            yrow(2, 8, 25, 38, -1), yrow(3, 16, 25, 54, 61),
            yrow(3, 16, 24, 54, 60)]
    status, _, target = yale_family(rows)
    assert status == "issued" and target["wait"] == 0 and not target["event"]


def test_source_projection_exposes_only_earlier_landmark():
    row = {"C": 20, "D": 44, "E": 96}
    assert paris_family(row, 96, prefix_only=True)[2] == {}


def test_complete_development_lifetimes_keep_unobserved_and_simultaneous_sisters():
    from repeat_hspc_sister_source import development_lifetimes
    assert development_lifetimes({"C": 20, "D": "NA", "E": 90}) == (70, 0, 70, 0)
    assert development_lifetimes({"C": 20, "D": 44, "E": 44}) == (24, 1, 24, 1)
    assert development_lifetimes({"C": "NA", "D": 44, "E": 50}) is None
