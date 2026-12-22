"""Small, numerical and isolation examples for the study 608 transfer procedure."""
from zipfile import ZipFile

import numpy as np
import pytest

from vhcell import systems_pathways as model


def test_project_human_sets_on_exact_members_and_deduplicate(tmp_path):
    symbols = [f'g{i}' for i in range(301)]
    with ZipFile(tmp_path / 'ReactomePathways.gmt.zip', 'w') as archive:
        rows = [f'event\tR-{species}-{k}\t' + '\t'.join(members) for k,(species,members) in enumerate([
            ('HSA',symbols[:9]+['other','g0']), ('HSA',symbols[8::-1]), ('HSA',symbols[:8]),
            ('HSA',symbols),('HSA',symbols[-12:]),('MMU',symbols[:17])])]
        archive.writestr('ReactomePathways.gmt','\n'.join(rows))
    encoded = model.memberships(tmp_path,symbols)
    assert encoded.shape == (301,2)
    assert set(map(tuple,encoded.T.toarray())) == {
        tuple(np.arange(301)<9),tuple(np.arange(301)>=289)}


def test_permutation_preserves_gene_degrees_and_panel_sizes():
    rng = np.random.default_rng(44)
    folds = model.groups(64)
    mapping = model.sparse.csr_matrix(rng.integers(2,size=(64,5),dtype=int)).astype(float)
    randomized = model.rewire(mapping,folds)
    assert (mapping!=randomized).nnz>0
    np.testing.assert_array_equal(mapping.sum(axis=1),randomized.sum(axis=1))
    for group in range(4):
        rows = folds==group
        np.testing.assert_array_equal(mapping[rows].sum(axis=0),randomized[rows].sum(axis=0))
    assert (model.rewire(mapping,folds)!=randomized).nnz==0


def test_event_features_by_direct_arithmetic_excluding_both_focal_and_calibration():
    # The second set has one reference gene in each panel and is ineligible.
    folds = np.repeat(np.arange(4),2)
    mapping = np.zeros((8,2))
    mapping[[0,2,4,5,6,7],0] = 1
    mapping[[1,4,6],1] = 1
    design = model.sparse.csr_matrix(mapping)
    wave = np.zeros((8,1,3))
    wave[4:,0] = [[1,1,1],[1,5,1],[1,2,-1],[1,2,-1]]
    wave[:4] = 20
    plain,consensus = model.event_terms(wave,design,folds,0)
    # Clipping makes both panel means 2 at the central time, variance 1/2.
    q0, q1 = 2/(2+1e-8),8/(8+.5+1e-8)
    np.testing.assert_allclose(plain[0,0],[1,1,2,0,1,2,0,40])
    np.testing.assert_allclose(consensus[0,0],[q0,q1,0,q0,2*q1,0,40*q1,2*q1-q0])
    assert np.all(plain[1]==0) and np.all(consensus[1]==0)
    wave[2:4] *= -1
    again = model.event_terms(wave,design,folds,0)
    np.testing.assert_array_equal(plain[0],again[0][0])
    np.testing.assert_array_equal(consensus[0],again[1][0])


def test_clock_interpolation_origin_hold_and_missing_support():
    t = np.array([5,10,20])
    y = np.array([[1,np.nan,4],[np.nan,2,np.nan],[np.nan]*3])
    expected = [[0,.5,2,3,4],[0,.5,2,2,2],[0]*5]
    np.testing.assert_allclose(model.interpolate(t,y,np.array([0,2.5,10,15,50])),expected)


def test_pseudo_responses_excluded_from_all_features_at_their_clock_or_entire_assay():
    names = np.array(list('abcdef'))
    times = np.array([5,10,20])
    y = np.arange(18,dtype=float).reshape(6,3)
    first = (names,times,y)
    other = (names,np.array([10,20]),y[:,:2].copy()+3)
    single = model.pseudo([first])[0]
    pair = model.pseudo([first,other])[0]
    y[:,1] += 100
    changed = model.pseudo([first])[0]
    np.testing.assert_array_equal(single[1][:,1], changed[1][:,1])
    assert np.all(changed[2][:,1]-single[2][:,1]==100)
    y[:] = -50
    np.testing.assert_array_equal(pair[1],model.pseudo([first,other])[0][1])


def test_shrinkage_matches_exact_breakpoint_search_with_zero_and_outside_solutions():
    x,y,w = np.array([-1,1,0,2,1.]),np.array([-.7,.1,1,1.6,-5]),np.array([1.,2,1,3,1])
    slope = model.multiplier(x,y,w)
    assert slope == .8
    for a in np.linspace(0,1,101):
        assert np.dot(w,abs(y-x*slope)) <= np.dot(w,abs(y-x*a))+1e-12
    assert model.multiplier(np.zeros(5),y,w) == 0.
    assert model.multiplier(x,-x,w) == 0.
    assert model.multiplier(x,2*x,w) == 1.


def test_ridge_matches_weighted_augmented_system():
    x = np.arange(24.).reshape(8,3)
    x[:,1] = 1
    x[:,2] %= 7
    w = np.arange(1.,9)
    y = np.sin(w)
    z = x-x.mean(axis=0)
    sigma = np.sqrt(np.average((z-np.average(z,axis=0,weights=w))**2,axis=0,weights=w))
    basis = np.column_stack((np.ones(8),z/np.where(sigma>0,sigma,1)))
    matrix = np.vstack((basis*np.sqrt(w[:,None]),np.diag([0,1,1,1])*np.sqrt(w.sum()*.01)))
    params = np.linalg.lstsq(matrix,np.r_[np.sqrt(w)*y,np.zeros(4)],rcond=None)[0]
    np.testing.assert_allclose(model.ridge(x,y,w,x),basis@params,atol=1e-12)


@pytest.mark.parametrize('paired',[False,True])
def test_prediction_group_inputs_cannot_change_calibration_or_other_prediction_genes(paired):
    size = 240
    names = np.array([str(i) for i in range(size)])
    t = np.array([10,20,60])
    rng = np.random.default_rng(10)
    y = rng.normal(size=(size,len(t)))
    training = [(names,t,y)]
    if paired:
        training.append((names,t[:2],y[:,:2]*.8))
    groups = model.groups(size)
    affected, control = np.flatnonzero(groups==0)[:2]
    mapping = model.sparse.csr_matrix(rng.integers(2,size=(size,10))).astype(float)
    query = np.array([0,5,60,90])
    baseline = model.forecasts(training,names,query,mapping)
    y[affected] += 100
    changed = model.forecasts(training,names,query,mapping)
    assert tuple(baseline) == model.NAMES and len(baseline)==9
    for name,pred in baseline.items():
        assert pred.shape == (size,4) and np.isfinite(pred).all()
        assert np.all(pred[:,0]==0)
        np.testing.assert_array_equal(pred[:,2],pred[:,3])
        np.testing.assert_array_equal(pred[control],changed[name][control])
    with pytest.raises(ValueError):
        model.forecasts(training,names[::-1],query,mapping)
