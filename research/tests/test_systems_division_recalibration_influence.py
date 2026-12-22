import numpy as np
from scripts import systems_division_recalibration as m
from scripts import systems_division_recalibration_influence as influence


def test_reweight_and_delete_each_field():
    p = np.array([.22,.1,.07,.45,.04,.01,.05,.22])
    event = np.array([0,1,1,0,1,0,1,1])
    field = np.array([1,1,1,2,3,3,3,4])
    summary = influence.explain(p,event,field)
    assert summary['active']==3
    np.testing.assert_allclose(summary['equal_cell'],m.evidence(p,event,np.ones(len(p)))[0])
    np.testing.assert_allclose(summary['gate'],m.evidence(p,event,m.observe.weights(field))[0])
    for unit,record in zip(np.unique(field),summary['records'],strict=True):
        use = field!=unit
        weight = m.observe.weights(field[use])
        expected,ratio = m.evidence(p[use],event[use],weight)
        np.testing.assert_allclose(record['without'],expected)
        np.testing.assert_allclose(record['without_log_ratio'],ratio)
