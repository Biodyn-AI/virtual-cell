import numpy as np
from scripts import trajectory1067_issue as model


def test_identical_marginals_isolate_evidence_for_shared_motion():
    y = np.array([[1.,1.],[1.,-1.],[0.,0.],[1.,np.nan],[np.nan,2.],[np.nan,np.nan]])
    for cov in [np.eye(2),np.array([[1.,.6],[.6,1.]])]:
        signals = model.evidence(y,cov)
        np.testing.assert_array_equal(signals[3:],0.)
        if cov[0,1]==0.:
            np.testing.assert_array_equal(signals,0.)
        else:
            assert signals[0,0]>0>signals[1,0] and signals[0,1]==signals[1,1]
            np.testing.assert_allclose(signals[:3,4],.36)
            np.testing.assert_allclose(signals[1,0],.5*(1.-2.56/.64-np.log(.64)))
            assert signals[0,2]==1 and signals[1,2]==-1


def test_reversal_stays_in_mask_and_within_program_correlations_matter():
    y = np.array([[1.,0.,1.],[1.,np.nan,-3.],[1.,0.,-1.]])
    cov = np.eye(3)*.65+.35
    e = model.evidence(y,cov)
    np.testing.assert_allclose(e[:,3],e[::-1,0])
    np.testing.assert_allclose(e[[0,2],4],2*.35**2/1.35)


def test_no_auxiliary_reading_reverts_to_fixed_rule_at_every_time():
    t = np.array([45,90,120])
    q = np.array([20,120])
    y = np.array([[.2,.1,np.nan],[0.,0.,0.],[np.nan]*3])
    for lab in ('Kiselev','Weizmann'):
        pred,e,w = model.predict(lab,y,t,q,np.array([.04,.02,.08,.01]),np.eye(3),np.ones((3,2)))
        assert w[1]>.9999 and 0<=w[0]<w[1]
        assert pred.shape==(14,3,2)
        np.testing.assert_allclose(pred[0,[0,2]],pred[1,[0,2]])
        np.testing.assert_allclose(pred[1],pred[10]*(1 if lab=='Kiselev' else .375))
        np.testing.assert_array_equal(pred[-1],0.)
        assert np.isfinite(pred).all()
