import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from organoid_fitness import patient_test, select_pilot, lowrank_pilot, mix_absolute


def test_patient_split_never_splits_related_models():
    patients=np.array(['p1','p1','p2','p3','p4','p5'])
    tissues=np.array(['a','b','a','a','b','b'])
    keep=patient_test(patients,tissues)
    assert keep[0]==keep[1] and 0<keep.sum()<6


def test_landmarks_and_lowrank_recover_a_noise_free_assay():
    r=np.random.default_rng(3)
    train=r.normal(size=(25,3))@r.normal(size=(3,100))
    panel=select_pilot(train,8)
    assert len(set(panel))==8
    query=train[:3]*.7
    got=lowrank_pilot(train,query[:,panel],panel,3,.000001)
    np.testing.assert_allclose(got,query,atol=.00005)


def test_absolute_mixer_can_ignore_a_bad_expert():
    rng=np.random.default_rng(5)
    y=rng.normal(size=180); x=np.stack([y,y+2,rng.normal(size=len(y))],axis=1)
    w=mix_absolute(x,y)
    assert np.max(abs(x@w-y))<.005


def test_masked_patient_bootstrap_handles_partial_genes():
    from organoid_fitness_score import statistics
    y=np.array([[3.,np.nan,2.],[0.,1.,4.],[5.,2.,0.]])
    p=np.array([[2.,1.,0.],[1.,2.,5.],[4.,3.,1.]])
    w=np.array([[1.,1.,1.],[2.,0.,1.]])
    err,c=statistics(y,p,w,[np.array([0,2]),np.array([1])])
    ix=[0,0,2];real=y[ix];pred=p[ix]
    yc=real-np.nanmean(real,axis=0)
    pred=np.where(np.isfinite(real),pred,np.nan)
    pc=pred-np.nanmean(pred,axis=0)
    np.testing.assert_allclose(c[1],np.nansum(yc*pc)/np.sqrt(np.nansum(yc**2)*np.nansum(pc**2)))
    np.testing.assert_allclose(err[1],np.nanmean(abs(real-p[ix]),axis=1).mean())


def test_expected_followup_hits_treats_ties_as_random():
    from organoid_fitness_followup_value import expected_hits
    assert expected_hits(np.zeros(4),np.array([True,False,False,True]),2)==1
    assert expected_hits(np.array([-2,-1,-1,0]),np.array([True,True,False,False]),2)==1.5
