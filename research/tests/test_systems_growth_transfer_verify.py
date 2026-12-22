"""940. Separate comparison groups and reference normal equations."""
import numpy as np
import pandas as pd
import pytest
from scripts import systems_growth_transfer_score as scorer
from scripts import systems_growth_transfer_verify as audit


def test_complete_field():
    labels=[str(i) for i in range(309)]+scorer.src.NAMES
    names,ix=scorer.old.mix(labels)
    keys,members=audit.v.field(labels)
    assert names==keys
    for a,b in zip(audit.groups(members),scorer.groups(ix).values(),strict=True):
        np.testing.assert_array_equal(a,b)


def test_separate_equations_reject_changed_coefficients():
    rows = pd.DataFrame(dict(line=list('ABACDEFA'),pair=['PQ']*8,
             first=list('PQPQPPQP'),second=list('QPQPQQPQ'),dose_a=[1,2,1,2,1,1,2,1],
             dose_b=[2,1,2,1,2,2,1,2],a1=[50.,-5.,75.,20.,0.,5.,12.,60.],
             b1=[70.,0.,40.,110.,5.,4.,-60.,25.],
             date=['01/02/2012','01/05/2012','02/20/2012','01/10/2012',
                   '01/02/2012','01/02/2012','01/02/2012','02/03/2012']))
    rng = np.random.default_rng(77)
    y = rng.normal(size=6)*10.
    fits = np.sort(rng.normal(size=(8,3))*10.,axis=1)
    start = np.array([4.,5.])
    fold = np.array([0]*7+[-1])
    features,params = scorer.src.transfer(rows,y,fits,fold,start)
    check = audit.equations(rows,y,fits,fold,start,features,params)
    assert check['relative_residual']<2.e-9 and check['feature_gap']<2.e-10
    params[0,2,1] += .2
    with pytest.raises(AssertionError):
        audit.equations(rows,y,fits,fold,start,features,params)
