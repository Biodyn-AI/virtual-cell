"""Independent protocol cross-checks using fixed numbers only."""
import numpy as np
from scripts import systems_reliability_score_verify as audit
from scripts import systems_reliability_score as scoring
from vhcell.systems_field import build_field


def test_reconstruct_field_without_integer_specs():
    labels = [*scoring.CONTROLS] + [f"old{j}" for j in range(171)]
    names, spec = build_field(labels)
    for d in [0.,1.,.25,.3543813214427659]:
        groups, _ = scoring.groups(spec,d)
        assert groups == audit.membership(labels,names,d)


def test_paired_criteria_separate_omissions_from_primary():
    def panel(value, n):
        comparisons = ["field","corrected","older",*sum(audit.TESTS.values(),[])]
        return dict(n=1200,draws=n,records=[dict(comparison=k,draws=d,lower_97_5=value,
                    gain=value,omissions=[value]*3) for d in n for k in comparisons])
    good = {"primary":panel(.01,[16384,65536]),"omit1":panel(.01,[16384])}
    assert audit.decide({"Turku":good})["field"]["pass"]
    good["omit1"] = panel(-.01,[16384])
    assert not audit.decide({"Turku":good})["field"]["pass"]
    del good["omit1"]
    good["primary"]["records"][0]["omissions"][1]=0
    assert not audit.decide({"Turku":good})["field"]["pass"]


def test_fixed_archive_numeric_fields():
    row = dict(model="reliability",comparison="x",winner="x",rivals="1",draws="65536",
               undefined="41",omissions="[0.1, -0.5]",gain="0.08",upper_pct_95="")
    parsed = audit.numerical(row)
    assert parsed["undefined"]==41 and parsed["upper_pct_95"] is None
    np.testing.assert_array_equal(parsed["omissions"],[.1,-.5])
    assert parsed["draws"]==65536 and parsed["gain"]==.08 and parsed["winner"]=="x"
