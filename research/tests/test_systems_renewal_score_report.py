"""Conjunctive promotion gates with synthetic records."""
from scripts import systems_renewal_score_report as report


def mock_records():
    keys = sorted(set(["field"]+sum(report.TESTS.values(),[])))
    return {site:{k:dict(n=1234,draws=[16384,65536] if k == "primary" else [16384],
                  records=[dict(draws=d,comparison=arm,lower_97_5=.1,gain=.2,omissions=[.1,.2])
                           for d in ([16384,65536] if k == "primary" else [16384]) for arm in keys])
                  for k in (["primary","omit1","omit2","omit3"] if site == "Boston" else ["primary"])}
            for site in ["Boston","EMBL"]}


def test_promotion():
    trials = mock_records()
    assert report.decide(trials)["success"]
    trials["Boston"]["omit2"]["records"][0]["gain"] = -.1
    assert not report.decide(trials)["success"]
    trials = mock_records()
    trials["EMBL"]["primary"]["draws"] = [16384]
    assert not report.decide(trials)["success"]


def test_controls_and_omissions():
    trials = mock_records()
    for r in trials["EMBL"]["primary"]["records"]:
        if r["draws"] == 65536 and r["comparison"] == "renewal_no_routing":
            r["lower_97_5"] = -.1
        if r["draws"] == 16384 and r["comparison"] == "field":
            r["omissions"] = [-.1,.2]
    decision = report.decide(trials)
    assert not decision["success"]
    assert not decision["mechanism"]["routing"]
    assert decision["mechanism"]["lifetimes"]
