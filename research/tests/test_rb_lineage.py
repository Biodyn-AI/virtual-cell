import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_second_bolus_keeps_the_intracellular_state_and_absolute_clock():
    from rb_lineage_native import two_days
    calls = []
    def evolve(start, times):
        calls.append((start.copy(), times.copy()))
        return start[:, None] + np.array([[0], [1]]) * (times - times[0])
    def renew(state):
        return np.array([1., state[1]])
    rows = two_days(np.array([2., 5.]), evolve, renew)
    assert len(calls) == 3
    assert calls[1][1][0] == calls[2][1][0] == 24
    assert calls[2][0] == pytest.approx([1, 29])
    assert rows["single"][:, -1] == pytest.approx([2, 53])
    assert rows["refreshed"][:, -1] == pytest.approx([1, 53])
    assert rows["refreshed"].shape == (2, 97)


def test_known_birth_requires_two_contemporaneous_daughters_and_visibility(tmp_path):
    from rb_lineage_division import views
    import csv
    p = tmp_path / "EGF_1.csv"
    with p.open("w") as fh:
        w = csv.writer(fh); w.writerow("well field lineage TID motherID tmin".split())
        for ident, parent, begin, end in [(1,0,0,1), (2,1,2,17), (3,1,2,14), (4,2,18,36), (5,2,18,36)]:
            for frame in range(begin,end+1):
                w.writerow(["A02","f","l",ident,parent,frame*30])
    rows = views(p)
    early = [r for r in rows if r["age"] == 6 and r["hour"] == 7]
    assert len(early) == 2
    assert sorted((r["split"],r["resolved"]) for r in early) == [(False,False),(True,True)]
    truncated = views(p, cutoff=7)
    assert [(r["id"],r["age"],r["hour"]) for r in truncated] == [(r["id"],r["age"],r["hour"]) for r in early]


def test_relative_signal_washout_and_lag():
    from rb_lineage_division import signal_at
    hours = np.arange(49.)
    curve = np.maximum(hours-12, 0)
    assert signal_at(hours, curve, [12], True)[0] == 0
    assert signal_at(hours, curve, [30], True)[0] == pytest.approx(5.5)
    assert signal_at(hours, curve, [30], False)[0] == 18


def test_sister_feature_excludes_a_future_split():
    from rb_sister_transfer import family_features
    k = ("A","f","line",2)
    parent, sister = (*k[:-1],1), (*k[:-1],3)
    history = ({}, {k:1}, {parent:0.,k:14.,sister:14.}, {parent:14.,sister:32.}, {parent:[k,sister]})
    assert family_features(k,31.5,history) == pytest.approx([1, (14-20)/12, 0, 0])
    assert family_features(k,38.,history) == pytest.approx([1, (14-20)/12, 1, np.exp(-1)])


def test_measured_lag_never_interpolates_using_future_specimens():
    from rb_sister_transfer import measured_lag
    signal = {"hours":[0,1,4,8,24], "OSM":[0,0,0,0,100.]}
    assert measured_lag(23.5,"OSM",signal) == 0.
    assert measured_lag(36,"OSM",signal) == pytest.approx(94.375)


def test_graph_sister_history_preserves_age_and_separates_missing_links():
    from sister_clock_transfer import graph_landmarks
    # Founder splits at frame 1. Each daughter persists until age 6 h.
    # One divides at frame 26; the other is still tracked through age 12 h.
    sites = [[0,1,30.,30.]]
    edges = []
    prev = [1,1]
    for i in range(1,51):
        current = [i*10 + 2, i*10 + 3]
        if i>25:
            current = [i*10 + 2,i*10+3,i*10+4]
        for j,cell in enumerate(current):
            sites.append([i,cell,30.,30.])
            edges.append([prev[min(j,len(prev)-1)],cell])
        prev = current
    view={"spots":sites,"edges":edges,"counts":[1]+[2]*25+[3]*25}
    rows=graph_landmarks("A",view,403.,297.,0,50)
    assert sum(r["split"] for r in rows if r["age"]==6) == 1
    assert sum(r["sister_divided"] for r in rows if r["age"]==6) == 0


def test_late_header_uses_instrument_time_and_checks_well():
    from sister_clock_times import verify
    old={"clock":"2025-07-02T18:49:18","tags":{"Plate":"Plate 1","Well":"A1"}}
    raw="<Meta><Plate>Plate 1</Plate><Well>A1</Well><Date>07/05/25</Date><Time>18:49:28</Time></Meta>"
    assert verify(raw,old,288)["seconds_from_nominal"] == 10
    with pytest.raises(ValueError,match="field"):
        verify(raw.replace("A1","B1"),old,288)


def test_late_replay_requires_both_registered_frames(tmp_path, monkeypatch):
    import sister_clock_times as late
    from lineage_clock import save
    monkeypatch.setattr(late, "FIELDS", ("F",))
    save(tmp_path/"F-tiff-metadata.json.gz", {"field":"F", "n_frames":385, "images":{"1":{
        "file":"F/A_001.tif", "tags":{"Well":"A1"}, "clock":"2025-07-02T00:00:00"}}, "url":"example"})
    save(tmp_path/"F-late-clocks.json.gz", {})
    with pytest.raises(ValueError, match="frames"):
        late.run(tmp_path,tmp_path,False)
