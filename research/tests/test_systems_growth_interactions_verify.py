"""946. Check the independent replay and ability to catch a changed donor shift."""
import numpy as np
import pandas as pd
import pytest
from scripts import systems_growth_interactions_score as scorer
from scripts import systems_growth_interactions_verify as audit


def test_separate_fields():
    labels=[str(i) for i in range(318)]+scorer.src.NAMES
    names,ix=scorer.old.mix(labels)
    keys,members=audit.v.field(labels)
    assert names==keys
    for a,b in zip(audit.groups(members),scorer.groups(ix).values(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_separate_inverse():
    rng = np.random.default_rng(42)
    rows = pd.DataFrame(dict(line=list("ABCDEFGHBC"),pair=["PQ"]*10,
             first=list("PQPQPPQPPP"),second=list("QPQPQQPQQQ"),dose_a=[1]*10,dose_b=[1]*10))
    for j in ('a','b'):
        for i in range(3):
            rows[j+str(i)] = rng.uniform(-20,110,size=10)
    y = rng.normal(45,50,8)
    fits = rng.normal(40,25,(10,3))
    start = np.array([4.,5.])
    fold = np.array([0]*9+[-1])
    features,shifts = scorer.src.transfer(rows,y,fits,fold,start)
    check = audit.equations(rows,y,fits,fold,start,features,shifts)
    assert check['feature_gap']<2.e-8 and check['shift_gap']<1.e-9
    shifts[0,2] += .2
    with pytest.raises(AssertionError):
        audit.equations(rows,y,fits,fold,start,features,shifts)
