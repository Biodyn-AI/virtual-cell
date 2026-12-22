"""Study 992. Test verification using a wrong coefficient and misordered branches."""
import numpy as np
import pytest
from test_systems_growth_calibration import earlier,synthetic
from scripts import systems_growth_calibration as m
from scripts import systems_growth_calibration_verify as review
from scripts import systems_growth_calibration_score as scorer


@pytest.mark.parametrize('linear',[True,False])
def test_gradient_check_detects_tampering(linear):
    p,z,y,w = synthetic()
    beta,record = m.fit(p,z,y,w,linear)
    audit = review.calibration(p,z,y,w,beta,linear)
    assert abs(record['objective']-audit['loss'])<1.e-10
    assert audit['stationarity']<1.e-5
    beta[0,0] += .01
    with pytest.raises(AssertionError):
        review.calibration(p,z,y,w,beta,linear)


def test_separate_root_and_correction():
    p,z,y,w = synthetic()
    for linear in (False,True):
        beta,_ = m.fit(p,z,y,w,linear)
        prediction = m.median(p,z,beta,linear)
        expected = review.center(p,z,beta,linear)
        np.testing.assert_allclose(prediction,expected,rtol=0.,atol=1.e-10)
    np.testing.assert_array_equal(review.branch([1.,2.,3.,5.],[2.,1.,3.,4.],[1.,1.,3.,4.5]),[0,1,0,2])


def test_registry_independent():
    labels = earlier()+m.NAMES
    names,entries,groups = scorer.field(labels)
    keys,index,partitions = review.registry(labels)
    assert names==keys and list(groups)==review.KEYS
    np.testing.assert_array_equal(entries,[(k[0],k[-1]) for k in index])
    for g,s in zip(groups.values(),partitions,strict=True):
        np.testing.assert_array_equal(g,s)
