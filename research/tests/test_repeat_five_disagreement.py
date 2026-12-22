import numpy as np
import pytest

from scripts.repeat_five_disagreement import METHODS, SOURCES, changes, transfer, fits


def estimates():
    rng = np.random.default_rng(550)
    held = rng.random((4,14,128,6))
    target = rng.random((4,128,6))
    queries = [rng.random((14,k,6)) for k in (21,22,23,24)]
    return held,target,queries


def test_all_groupings_match_explicit_ridge_on_observations():
    held,target,queries = estimates()
    results = list(transfer(held,target,queries))
    rng = np.random.default_rng(408)
    errors = target-held.mean(1)
    shuffled = np.array([[rng.permutation(block) for block in np.split(rows,4)] for rows in errors])
    for i,query in enumerate(queries):
        assert results[i].shape==(query.shape[1],6,16)
        # Compare all groupings against a direct calculation on one protein at a time.
        for marker in (0,5):
            for j in range(4):
                persons = slice(None) if j<2 else [i]
                markers = slice(None) if j%2==0 else [marker]
                x = held.transpose(0,2,3,1)[persons][:,:,markers].reshape(-1,14)
                z = query[:,:,marker].T
                a = x.mean(1,keepdims=True)-.5
                dx = x-x.mean(1,keepdims=True)
                w = a.T@dx/((a*a).sum()+len(a)*1.e-4)
                dx -= a@w
                dz = z-z.mean(1,keepdims=True)-(z.mean(1,keepdims=True)-.5)@w
                for m,err in enumerate([errors,shuffled.reshape(errors.shape)]):
                    y = err[persons][:,:,markers].ravel()
                    for k,reg in enumerate([.0001,.001]):
                        beta = np.linalg.lstsq(np.vstack([dx,np.sqrt(len(y)*reg)*np.eye(14)]),
                                                np.r_[y,np.zeros(14)],rcond=None)[0]
                        np.testing.assert_allclose(results[i][:,marker,8*m+2*j+k],dz@beta,
                                                   atol=2.e-13,rtol=0.)


def test_only_pooled_changes_use_someone_elses_labels():
    h,t,q = estimates()
    before = next(transfer(h,t,q))
    t[1:] = 0.
    after = next(transfer(h,t,q))
    np.testing.assert_array_equal(before[:,:,[4,5,6,7,12,13,14,15]],
                                  after[:,:,[4,5,6,7,12,13,14,15]])
    assert np.abs(after[:,:,:4]-before[:,:,:4]).max()>.01


def test_identical_forecasts_and_incomplete_groups():
    h,t,q = estimates()
    for change in transfer(np.ones_like(h)*.5,t,q):
        np.testing.assert_array_equal(change,np.zeros_like(change))
    with pytest.raises(ValueError):
        next(transfer(h[:,:,:127],t,q))
    with pytest.raises(ValueError):
        next(transfer(h,t,q[1:]))


def test_source_only_changes_have_original_baselines():
    rng = np.random.default_rng(356)
    src = {k:rng.random((8,6)) for k in SOURCES}
    src['readout_start'] = np.mean([src[k] for k in ('matched','expanded_split','expanded_press')],0)
    x = changes(src)
    assert x.shape==(8,6,13)
    np.testing.assert_array_equal(x[:,:,0],src['path_32']-.5)
    np.testing.assert_array_equal(x[:,:,4],src['joint_split_raw']-src['expanded_split'])
    np.testing.assert_array_equal(x[:,:,11],src['coupled_direct']-src['matched'])
    np.testing.assert_array_equal(x[:,:,12],src['coupled_mean']-src['readout_start'])
    with pytest.raises(ValueError):
        changes(dict(src,attention=src['matched']))
    with pytest.raises(ValueError):
        changes(dict(reversed(list(src.items()))))
    with pytest.raises(ValueError):
        changes(dict(src,readout_start=src['matched']))


def test_held_site_excluded_and_design_masks_are_exact():
    rng = np.random.default_rng(213)
    base = rng.normal(size=(4,160,98))
    grams = dict(zip('abcd',base.transpose(0,2,1)@base/160,strict=True))
    values = fits(grams,'b')
    assert tuple(values)==METHODS
    grams['b'][:] = np.nan
    rerun = fits(grams,'b')
    indices = [np.r_[:81],np.r_[:81,89:97],np.r_[:85],np.r_[:81,85:89],
               np.r_[:68,81:89],np.r_[:89]]
    for (name,v),ids in zip(values.items(),indices,strict=True):
        np.testing.assert_array_equal(v,rerun[name])
        np.testing.assert_array_equal(np.flatnonzero(v),ids)
    with pytest.raises(ValueError):
        fits(grams,'other')
