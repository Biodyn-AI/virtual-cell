"""Numerical and disjointness checks for intervention transfer."""
import numpy as np
import pytest

from vhcell import systems_anchor as model


def test_pulse_and_rescaling():
    times = np.array([15.,30.,60.,120.,240.])
    basis = model.basis(np.array([30.,np.nan,240.]),times)
    direct = np.array([1-2**-.5,.5,.25,.5/8,.5/128])
    np.testing.assert_allclose(basis[0,:,0]/basis[0,1,0],direct/.5)
    np.testing.assert_allclose(basis[0,:4,3],0.)
    np.testing.assert_array_equal(basis[1],basis[2])
    np.testing.assert_allclose((basis**2).sum(axis=2).mean(axis=1),1.)
    similarity = model.overlap(basis,3)
    np.testing.assert_allclose(similarity[:,3],1.)
    assert np.all((similarity>=0)&(similarity<=1))
    assert np.all(similarity[:,0]<1)


def test_lone_fold_center_and_noise_exclude_held_genes():
    y = np.array([[1.,np.nan],[3.,np.nan],[2.,np.nan],[55.,-55.]])
    training = np.array([True,True,True,False])
    centered,noise = model.adjust(y,training)
    np.testing.assert_allclose(noise,[1/.67449,.05])
    np.testing.assert_allclose(centered[:3,0],[-1,1,0])
    assert np.isnan(centered[:3,1]).all()
    np.testing.assert_array_equal(centered[3],[3,-3])


def test_scalar_and_matrix_response_against_independent_weighted_augmented_solve():
    calendar = np.array([15.,40.,90.,120.,180.,300.])
    matrix = model.basis(np.array([30,80,240,100]),calendar)
    columns = np.array([1,2,3,3,5])
    y = np.array([[1.,2.,np.nan,1.,3.],[0.,0.,0.,0.,0.],[np.nan]*5,[0.,-1.,1.,-2.,np.nan]])
    noise = np.array([.1,.3,.2,.1,.4])
    forecast = model.solve(matrix,columns,y,noise)
    assert np.isfinite(forecast).all()
    for i, row in enumerate(y):
        mask = np.isfinite(row)
        if not mask.any() or np.sum(row[mask]**2-noise[mask]**2)<=0:
            np.testing.assert_array_equal(forecast[i],np.zeros(len(calendar)))
            continue
        v = (row[mask]**2-noise[mask]**2).mean()
        design = np.vstack([np.eye(6)/np.sqrt(v),matrix[i,columns[mask]]/noise[mask,None]])
        target = np.r_[np.zeros(6),row[mask]/noise[mask]]
        beta = np.linalg.lstsq(design,target,rcond=None)[0]
        np.testing.assert_allclose(forecast[i],matrix[i]@beta,atol=2e-13)


def test_rotation_has_no_fixed_points_and_balanced_weights():
    n = 23
    w = np.arange(n,dtype=float)
    values,index,label,weight = model.rotations(w)
    np.testing.assert_array_equal(values[label==1],w)
    assert np.all(values[label==0]!=w[index[label==0]])
    np.testing.assert_allclose(weight[label==0].sum(),weight[label==1].sum())
    for i in range(1,9):
        np.testing.assert_array_equal(values[i*n:(i+1)*n],np.roll(w,(i*n)//9))
    np.testing.assert_allclose(model.support(np.array([0.,.3,.5,.6,1.])),[0.,0.,0.,1/3,1.])


def test_shuffled_within_groups_preserves_missing():
    values = np.arange(60,dtype=float)
    values[::7] = np.nan
    groups = model.folds(len(values))
    random = model.shuffled(values,groups)
    for i in [0,1]:
        np.testing.assert_array_equal(np.sort(random[groups==i]),np.sort(values[groups==i]))
    np.testing.assert_array_equal(np.isnan(random),np.isnan(values))
    assert np.nanmax(abs(random-values))>0


def test_reference_controls_no_double_weight_missing_anchor_interpolation():
    genes = np.arange(3)
    y = np.array([[1.,4.],[np.nan,np.nan],[0.,np.nan]])
    sources = [(genes,np.array([60.,120.]),y)]
    query = np.array([30.,60.,90.,120.,180.])
    raw = model.simple(sources,np.array([2.,2.,np.nan]),query)
    np.testing.assert_allclose(raw['anchor_only'][0],[.5,1,1.5,2,2])
    np.testing.assert_allclose(raw['anchor_mean'][0],[.5,1,2,3,3])
    np.testing.assert_allclose(raw['anchor_insert'][0],[.5,1,2,3,3])
    np.testing.assert_allclose(raw['anchor_insert'][1],[.5,1,1.5,2,2])
    for values in raw.values():
        np.testing.assert_array_equal(values[2],np.zeros(5))


def _synthetic():
    rng = np.random.default_rng(16)
    n = 280
    genes = np.array([str(i) for i in range(n)])
    source = rng.normal(0,.3,(n,3))
    anchor = source[:,1]+rng.normal(0,.08,n)
    anchor[:2] = np.nan
    source[1:3] = np.nan
    training = [(genes,np.array([20.,90.,180.]),source)]
    return training,genes,np.array([0.,30.,90.,120.,180.,240.]),np.full(n,90.),anchor


def test_application_no_anchor_ablation_and_order():
    training,genes,query,half,anchor = _synthetic()
    first = model.forecasts(training,genes,query,half,anchor)
    no_anchor = model.forecasts(training,genes,query,half,np.full(len(genes),np.nan))
    assert tuple(first)==model.NAMES and len(first)==12
    np.testing.assert_array_equal(first['anchor_source'],no_anchor['anchor_source'])
    np.testing.assert_array_equal(no_anchor['anchor_transport'],first['anchor_source'])
    np.testing.assert_array_equal(first['anchor_source'][0],first['anchor_transport'][0])
    np.testing.assert_array_equal(first['anchor_joint'][2],first['anchor_transport'][2])
    for y in first.values():
        assert y.shape==(len(genes),len(query)) and np.isfinite(y).all()
        assert np.all(y[:,0]==0)
        np.testing.assert_array_equal(y[:,-1],y[:,-2])
        assert np.all(y[1]==0)
    with pytest.raises(ValueError):
        model.forecasts(training,genes[::-1],query,half,anchor)


def test_other_prediction_genes_cannot_influence_focal_nonshuffled_estimates():
    training,genes,query,half,anchor = _synthetic()
    fold = model.folds(len(genes))
    other, focal = np.flatnonzero(fold==1)[10:12]
    before = model.forecasts(training,genes,query,half,anchor)
    training[0][2][other,:] = 50
    anchor[other] = -50
    after = model.forecasts(training,genes,query,half,anchor)
    for method in set(before)-{'anchor_shuffle'}:
        np.testing.assert_array_equal(before[method][focal],after[method][focal])


def test_two_sources_coincident_knots_query_calendar_invariance():
    training,genes,query,half,anchor = _synthetic()
    training.append((genes,np.array([30.,90.,120.]),training[0][2]*.8))
    full = model.forecasts(training,genes,query,half,anchor)
    sub = model.forecasts(training,genes,query[::2],half,anchor)
    for k in full:
        np.testing.assert_array_equal(full[k][:,::2],sub[k])
