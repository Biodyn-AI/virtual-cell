from pathlib import Path
import numpy as np
import pytest

from scripts import systems_assembly_score as s
from scripts import systems_assembly_score_verify as audit
from vhcell.systems_field import build_field


def test_full_definition():
    labels=list(s.MODES)+["old"+str(i) for i in range(193)]
    names,spec=build_field(labels)
    parts=s.groups(spec)
    assert len(names)==65417
    assert parts==audit.families(labels,names)
    assert set(parts["field"])|set(parts["own_pairs"])==set(range(1,65417))
    assert not(set(parts["field"])&set(parts["own_pairs"]))
    assert len(parts["field"])==64792 and len(parts["older"])==55777
    assert len(parts["pre668"])==43776 and len(parts["added668"])==715
    assert len(parts["current"])==330 and len(parts["cross"])==8685
    assert set(parts["older"])|set(parts["cross"])|set(parts["current"])==set(parts["field"])
    assert parts["corrected"]==parts["field"]
    assert names[parts["older"][0]]=="old0"


def test_reject_prospective_or_unsupported():
    for site in ("Amsterdam","New","B-cell"):
        with pytest.raises(ValueError):
            s.historical(Path("/unused"),site)
    guard=s.protect(False)
    for path in ("/tmp/amsterdam/protein.npz","/tmp/Turku/score_only/matrix.txt",
                 "/tmp/protein.xlsx","/tmp/Bcell/measurements.tsv"):
        with pytest.raises(PermissionError):
            guard("open",(path,))
    guard("open",("/registered/inputs/Turku.npz",))
    with pytest.raises(PermissionError):
        s.protect(True)("open",("/tmp/predict/Amsterdam/protein.npz",))


def test_group_reselection_can_differ_from_any_one_fixed_minimum():
    sums=np.array([[1.,0.,4.,3.],[1.,4.,0.,3.]])
    names=["assembly","a","b","c"]
    rows=list(s.before.old.paired(sums,np.array([1,1]),names,dict(field=[1,2,3],single=[1,2,3]),32,True))
    assert rows[-1]["winner"] in ("a","b") and rows[-1]["gain"]==1.
    assert rows[-1]["omissions"]==[-1.,-1.]


def test_gate_requires_both_repetitions_and_omissions():
    primary=dict(draws=[16384,65536],n=1200,
                 records=[dict(draws=n,comparison="field",lower_97_5=.01,omissions=[.001])
                          for n in (16384,65536)])
    omission=dict(draws=[16384],records=[dict(draws=16384,comparison="field",gain=.1)])
    assert audit.passed({"primary":primary,"omit1":omission},"field")
    omission["records"][0]["gain"]=-.1
    assert not audit.passed({"primary":primary,"omit1":omission},"field")
    primary["draws"]=[16384]
    assert not audit.passed({"primary":primary},"field")
