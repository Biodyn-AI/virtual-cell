"""Study 984. Cross-pair retrieval and the complete 979 comparison field."""
import numpy as np
import pandas as pd
from test_systems_growth_edges import labels
from scripts import systems_growth_neighbors as model
from scripts import systems_growth_neighbors_score as score


def distances(panel,center=False,singles=False):
    # Direct definition over common lines, including incomplete panels.
    output = np.full((len(panel),len(panel)),np.inf)
    for i,a in enumerate(panel):
        for j,b in enumerate(panel):
            ok = np.isfinite(a[:,0]+b[:,0])
            if ok.sum()<3:
                continue
            def values(x):
                s = np.arcsinh((100.-x[ok,:6])/25.)
                r = np.arcsinh(x[ok,6:15]/15.)
                return (s[:,[1,4]],r[:,[4]]) if center else (s,r)
            s,r = values(a)
            t,u = values(b)
            output[i,j] = ((s-t)**2).mean()+1./ok.sum()+(0 if singles else ((r-u)**2).mean())
    return output


def test_distances_match_direct_search_with_irregular_support():
    rng = np.random.default_rng(42)
    panel = rng.normal(70.,40.,size=(18,11,16))
    panel[rng.random((18,11))<.5] = np.nan
    got = model.distances(panel,np.arange(18))
    for matrix,flag in zip(got,[(True,False),(False,True),(False,False)],strict=True):
        np.testing.assert_allclose(matrix,distances(panel,*flag),rtol=0.,atol=1.e-11)


def test_select_excludes_folds_and_breaks_ties_by_canonical_order():
    d = np.array([[0,1.00000000001,1.,2.,3.,np.inf]])
    idx = model.select(d,np.array([0]),np.array([1,0,0,0,1,2]),2)
    assert idx.tolist()==[[1,2]]
    far = model.select(d,np.array([0]),np.array([1,0,0,0,1,2]),2,True)
    assert far.tolist()==[[3,1]]


def test_panel_symmetry_and_repeat_collapse():
    rows = pd.DataFrame(dict(pair=['a','a','a','a'],line=['a','a','c','b'],
                first=['a','b','a','a'],second=['b','a','b','b'],
                dose_a=[1.,2.,1.,1.],dose_b=[2.,1.,2.,2.]))
    rng = np.random.default_rng(123)
    raw = rng.uniform(-5.,120.,size=(4,2,3))
    raw[1] = raw[0,::-1]
    y = rng.normal(60.,9.,size=(4,3,3))
    y[1] = y[0].T
    panel = model.panel(raw,y,*model.grid.codes(rows))
    assert panel.shape==(1,3,16)
    np.testing.assert_allclose(panel[0,0,:6],np.sort(raw[0],axis=0).ravel())
    r = y[0]-model.grid.independent(raw)[0]
    np.testing.assert_allclose(panel[0,0,6:15].reshape(3,3),.5*(r+r.T))


def test_feature_values_with_missing_line_and_historical_coverage_gate():
    panel = np.full((3,4,16),100.)
    panel[0,3] = np.nan
    panel[1,3,6:15] = 110.
    panel[2,3] = np.nan
    vals = model.transfer(panel,np.array([0]),np.array([3]),np.array([[1,2]]),
                         np.array([[1.,2.,3.]]),np.array([90.]),np.array([80.]))
    np.testing.assert_allclose(vals[0],[*([10.]*9),0.,10.,1.,2.,2.5,110.,np.log(4.)])
    none = model.transfer(panel,np.array([0]),np.array([3]),np.array([[-1,-1]]),
                        np.array([[1.,2.,3.]]),np.array([90.]),np.array([80.]))
    np.testing.assert_array_equal(none,0.)
    assert model.high(np.array([54,54,60,53]),60,np.array([32,31,0,32]),
                      np.array([32,32,0,32])).tolist()==[True,False,False,False]


def test_fields_include_every_older_group_and_exclude_nominee():
    old = model.prior.src
    previous = labels()+old.primary.NAMES+old.prior.src.NAMES+old.NAMES
    names,entries,groups = model.prior.field(previous)
    field,extended,current = score.field(previous+model.NAMES)
    assert field[:len(names)]==names and field[-1]=='neighbors984' and not (extended[:-1]==717+1).any()
    np.testing.assert_array_equal(extended[:len(entries)],entries)
    for k,g in groups.items():
        np.testing.assert_array_equal(current['979_'+k],g)
    assert [len(current[k]) for k in ('all','singles','controls','matched','new_matched')]==[78136,394,45,1081,15]
    assert len(current)==46


def test_forecast_does_not_depend_on_other_visible_queries():
    rng = np.random.default_rng(42)
    slots = np.repeat(np.arange(20),5)
    frame = pd.DataFrame(dict(pair=slots,experiment=slots,plate=slots,first=slots,second=slots+1,
                              dose_a=0.,dose_b=1.,line=np.tile(np.arange(5),20)))
    # The target line is absent for each focal pair but present for all other pairs.
    rows = pd.concat([frame.drop([0,5]),frame.iloc[[0,5]]],ignore_index=True)
    raw = rng.uniform(-5.,120.,size=(100,2,3))
    y = rng.normal(60.,9.,size=(98,3,3))
    both = model.features(rows,raw,y,np.array([52.,40.]))
    alone = model.features(rows.iloc[:-1],raw[:-1],y,np.array([52.]))
    np.testing.assert_allclose(both['features'][:,0],alone['features'][:,0],rtol=0.,atol=1.e-12)
    assert both['features'][-1,0,11]>0 and both['active'][0]==alone['active'][0]
