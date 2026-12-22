"""Synthetic tests for the two-source RNA correction."""
import numpy as np
from vhcell import systems_triangulation as tri


def design(n=100):
    rng = np.random.default_rng(42)
    genes = np.array([f'g{i}' for i in range(n)])
    assays = {k:(genes,np.array(t),rng.normal(0,.1,(n,len(t)))) for k,t in
              [('GSE33538',[30,60,120]),('GSE53405',[20,40,60,120,240]),('E-MTAB-9881',[30,90,180])]}
    gains = {k:np.full(n,1. if k.startswith('E') else .65) for k in assays}
    history = np.array([[0.,0.,0.],[8.,1.,2.],[300.,.1,.6]])
    return assays,gains,rng.normal(size=n)*.12,history,np.linspace(1.,20.,n),np.linspace(40.,240.,n)


def test_center_ignores_application_and_missing_columns():
    y = np.array([[1.,np.nan],[3.,np.nan],[20.,50.]])
    fit = np.array([True,True,False])
    np.testing.assert_allclose(tri.center(y,fit),[[-1.,np.nan],[1.,np.nan],[18.,50.]],equal_nan=True)


def test_both_label_assays_absent_and_fold_noise_independent_of_application():
    training,gains,anchor,history,delay,half = design()
    fit = np.arange(len(half))%2==0
    before = tri.prepare(training,gains,None,fit)
    features = tri.programs(before)
    assert features==[['E-MTAB-9881'],['GSE33538','GSE53405']]
    for key in features[1]:
        training[key][2][:] *= -4.
    training['E-MTAB-9881'][2][~fit] *= 3.
    after = tri.prepare(training,gains,None,fit)
    for k in features[0]:
        np.testing.assert_equal(before[k].covariance,after[k].covariance)
        np.testing.assert_equal(before[k].y[fit],after[k].y[fit])
    q = np.array([30,60,90])
    x = tri.episode(before,features[0],anchor,q,history,delay,half,fit)
    z = tri.episode(after,features[0],anchor,q,history,delay,half,fit)
    for k in x:
        np.testing.assert_allclose(x[k][fit],z[k][fit],atol=2e-13)


def test_weighted_labels_native_masks_and_equal_programs():
    training,gains,*_ = design()
    training['E-MTAB-9881'][2][:30] = np.nan
    active = np.ones(100,bool)
    blocks = tri.prepare(training,gains,None,active)
    query = np.unique(np.concatenate([t for _,t,_ in training.values()]))
    parts = tri.labels(blocks,list(blocks),query,active)
    assert np.isclose(sum(np.sum(w) for i,j,y,w in parts),1.)
    assert all(np.isfinite(y).all() for i,j,y,w in parts)
    assert sum(len(y) for i,j,y,w in parts)==1010
    assert np.isclose(sum(np.sum(w) for i,j,y,w in parts[:3]),1/3)


def test_matched_controls_and_orientation():
    training,gains,anchor,history,delay,half = design()
    fit = np.arange(len(half))%2==0
    blocks = tri.prepare(training,gains,None,fit)
    q = np.array([30,60,90])
    a = tri.episode(blocks,list(blocks),anchor,q,history,delay,half,fit)
    b = tri.episode(blocks,list(blocks),-anchor,q,history,delay,half,fit)
    for arm in ['transfer','linear_corrected','no_anchor','residual']:
        design1 = tri.matrix(a,arm)
        design2 = tri.matrix(b,arm)
        for value in design1:
            assert np.isfinite(value).all()
        np.testing.assert_array_equal(design1[0],design2[0])
        if arm=='no_anchor':
            np.testing.assert_array_equal(design1[-1],design2[-1])
        else:
            assert np.any(design1[-1]!=design2[-1])
    np.testing.assert_array_equal(tri.matrix(a,'residual')[1],1.)
    np.testing.assert_array_equal(tri.matrix(a,'linear_corrected')[0],a['linear'])
    assert np.all(abs(tri.matrix(a,'transfer')[1])==1)
    assert not np.array_equal(a['anchored'],b['anchored'])
    assert tri.weighted_median(np.array([2.,1.,-1.]),np.array([.5,.4,.1]))==1.


def test_full_synthetic_issue_and_blank_gene():
    training,gains,anchor,history,delay,half = design(144)
    for _,_,y in training.values():
        y[0]=np.nan
    anchor[0]=np.nan
    q=np.array([15,40,90,180,300])
    out=tri.forecast(training,gains,anchor,q,history,delay,half,None)
    assert len(out)==28 and all(k.startswith('tri_') for k in out)
    assert all(v.shape==(144,5) and np.isfinite(v).all() for v in out.values())
    np.testing.assert_array_equal(out['tri_raw_half'],out['tri_raw']/2)
    np.testing.assert_array_equal(out['tri_trees'],(out['tri_first_tree']+out['tri_second_tree'])/2)
    np.testing.assert_allclose(out['tri_cascade'][0],0.,atol=1e-14)


def test_original_621_and_623_controls_on_synthetic_training_only():
    from scripts import systems_manchester_controls as controls
    from scripts import systems_cascade_issue as older
    training,gains,anchor,history,delay,half=design(120)
    _,t,y=training.pop(tri.M)
    gains.pop(tri.M)
    genes=training["GSE33538"][0]
    training[tri.K]=(genes,np.array([15,40,90,180,300]),np.c_[y,.5*y[:,:2]])
    gains[tri.K]=np.ones(len(genes))
    tech=np.full((120,6),.022)
    centers=tri.prepare(training,gains,tech,np.ones(len(genes),bool))
    for key,source in centers.items():
        exact=tri.assay_noise(source.times,source.y,tech if key==tri.K else None)
        np.testing.assert_array_equal(source.covariance,exact)
    predicted=tri.forecast(training,gains,anchor,controls.QUERY,history,delay,half,tech)
    maps={key:{"local":value} for key,value in gains.items()}
    maps[tri.M]={"local":np.ones(len(genes))}
    baseline=older.predictions(training,{tri.M:controls.QUERY},half,delay,history,maps,tech,anchor)[tri.M]
    for name in ("cascade","cascade_mean","cascade_no_anchor","cascade_smooth"):
        np.testing.assert_array_equal(predicted["tri_"+name],baseline[name])
    reference=controls.regression(training,gains,half,anchor,tech)
    for name,prior in (("first_tree","to_weizmann"),("second_tree","to_kiselev")):
        np.testing.assert_array_equal(predicted["tri_"+name],reference["ref_"+prior+"_trees"])
