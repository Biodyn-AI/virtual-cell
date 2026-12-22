"""Known-answer fixtures for source selection, assay conversion and paired fitting."""
import numpy as np
import pandas as pd
import pytest

from scripts import systems_growth_context as c


def test_project(tmp_path):
    p = tmp_path/'controls.csv'
    p.write_text('SCREENER,STUDY,PLATE,CELLNAME,VALID,NSC1,NSC2,CONTROLVALUE,TZVALUE,PERCENTGROWTH,TESTVALUE\n'
                 'FG,X,P,H,Y,2,4,50,5,forbidden,forbidden\n'
                 'FF,L,Q,L,Y,3,,forbidden,forbidden,forbidden,forbidden\n'
                 'FF,L,Q,L,Y,3,,65,10,forbidden,forbidden\n')
    meta = pd.DataFrame(dict(site=['FG','FF'],experiment=['X','L'],plate=['P','Q'],line=['H','L'],
                            valid=['Y','Y'],first=['2','3'],second=['4',None]),index=[0,2])
    np.testing.assert_equal(c.project(p,meta).to_numpy(),[[50,5],[65,10]])
    with pytest.raises(AssertionError):
        c.project(p,meta.assign(plate='Q'))


def test_alignment():
    meta = pd.DataFrame(dict(site=['FF']*5,experiment=['E']*5,line=['L']*5,
            first=['1','2','1','1','1'],second=['2',None,None,None,None],
            lot1=['X','Y','X','X','Z'],lot2=['Y']*5,
            a=[1.,2.,1.,1.,1.],b=[2.]*5,au=['M']*5,bu=['M']*5))
    ids,a,b,groups = c.match(meta,np.array([0]))
    assert ids.tolist()==[0,1,2,3] and groups.tolist()==[0,1,0,0]
    assert a.tolist()==[0] and b.tolist()==[1]


def test_physics():
    refs = np.array([[10.,2.],[10.,2.],[4.,3.]])
    growth = np.array([-50.,100.,200.])
    t = c.signal(growth,refs)
    np.testing.assert_allclose(t,[1.,10.,5.])
    np.testing.assert_allclose(c.percent(t,refs),growth)
    np.testing.assert_allclose(c.translate(growth,refs,refs),0.)
    assert c.translate(np.array([100.]),refs[:1],refs[2:])[0]==60.


def test_features_are_symmetric_and_keep_missing_rows():
    x = np.array([[100.,60.],[90.,90.],[55.,-10.],[20.,90.]])
    r = np.array([[[10.,5.],[12.,4.],[11.,2.]]]*4)
    start = np.array([80.,80.,-5.,20.])
    r[2,0] = [np.nan,1.]
    r[3,0] = [3.,3.]
    a,d,info = c.features(r,x,start,2)
    assert a.shape[0]==4 and np.isfinite(a).all() and np.isfinite(d).all()
    assert info['missing']==[2,0,0]
    b,e,_ = c.features(r[:,[0,2,1]],x[:,::-1],start,2)
    np.testing.assert_allclose(a,b)
    np.testing.assert_allclose(d,e)


def test_paired_fit():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(22,92))
    y = rng.normal(size=16)
    on,off = c.train(x,y,np.ones(16)/16,.35,8850,steps=4,tail=2,every=1,batch=10)
    assert on.shape==off.shape==(6,) and not np.array_equal(on,off)
    x[16:,88:] += 1.
    _,same = c.train(x,y,np.ones(16)/16,.35,8850,steps=4,tail=2,every=1,batch=10)
    np.testing.assert_array_equal(off,same)
