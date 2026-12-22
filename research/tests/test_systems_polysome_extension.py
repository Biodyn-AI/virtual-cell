"""Small synthetic study 839 equivalence and leakage checks."""
import inspect

import numpy as np
import pytest
from scipy import sparse

from scripts import systems_polysome_extension as extended
from scripts import systems_polysome_input as original
from scripts import systems_polysome_reliability as reliability
from vhcell import systems_polysome_programs as programs


def fixture(r):
    rng = np.random.default_rng(839)
    groups = np.arange(60)%4
    raw = rng.integers(1,90,(len(groups),2,2,r)).astype(float)
    raw[::7] = 0.
    visible = np.stack((raw[:,0,0],raw[:,0,1],raw[:,1,0]),axis=-1).transpose(1,0,2).copy()
    bio = rng.normal(size=(len(groups),8))
    networks = tuple(sparse.csr_matrix(rng.integers(-1,2,(len(groups),4))) for _ in range(3))
    profiles = tuple(rng.normal(size=(len(groups),3)) for _ in range(2))
    return raw,visible,groups,bio,networks+profiles


def test_exact_source_and_helper_identity():
    for source,dest in [(reliability.split,extended.split),(programs.fold,extended.fold),
                        (original.outcomes,extended.outcomes)]:
        expected = inspect.getsource(source)
        if source is original.outcomes:
            expected = expected.replace('split._','old.split._')
            before,after = 'not in (2, 3, 4)','not in (2, 3, 4, 5)'
        else:
            before,after = 'not in (2, 3)','not in (2, 3, 5)'
        assert expected.count(before)==1
        assert inspect.getsource(dest)==expected.replace(before,after)
    assert extended.old is original and extended.SCALES is original.SCALES
    for name in ('_tree','transport','programs','shuffle','Ridge','StandardScaler','METHODS'):
        assert getattr(extended,name) is getattr(programs,name)


@pytest.mark.parametrize('r',[2,3,4])
@pytest.mark.parametrize('q',[.1,1.])
def test_original_outputs(r,q):
    raw,x,groups,bio,priors = fixture(r)
    for a,b in zip(original.outcomes(raw,groups,q),extended.outcomes(raw,groups,q),strict=True):
        np.testing.assert_array_equal(a,b)
    if r<4:
        args = x,groups==0,q,bio
        for a,b in zip(reliability.split(*args),extended.split(*args),strict=True):
            np.testing.assert_array_equal(a,b)
        args = x,groups,0,q,bio,priors
        np.testing.assert_array_equal(programs.fold(*args),extended.fold(*args))


@pytest.mark.parametrize('q',[.1,1.])
def test_five_index_complements_and_visibility(q):
    raw,x,groups,bio,_ = fixture(5)
    y,reference = extended.outcomes(raw,groups,q)
    assert y.shape==reference.shape==(len(raw),5,2)
    for outer in range(4):
        held = groups==outer
        scales = np.empty((2,2,5))
        for state,fraction,k in np.ndindex(scales.shape):
            column = raw[~held,state,fraction,k]
            scales[state,fraction,k] = np.median(column[column>0])
        levels = np.log2(1+raw/(q*scales))
        delta = levels[:,1]-levels[:,0]
        direct = np.stack((delta[:,1],delta[:,1]-delta[:,0]),axis=2)
        np.testing.assert_array_equal(reference[held],direct[held])
        train,u,z = extended.split(x,held,q,bio)
        assert train.shape==(5*(~held).sum(),16) and z.shape==(5,held.sum(),16)
        np.testing.assert_array_equal(z[:,:,:3],levels[held].reshape(held.sum(),4,5)[:,:3].transpose(2,0,1))
        np.testing.assert_array_equal(z[:,:,8:],np.broadcast_to(bio[held],z[:,:,8:].shape))
        for k in range(5):
            others = [j for j in range(5) if j!=k]
            np.testing.assert_allclose(y[held,k],direct[held][:,others].mean(1),atol=2.e-15)
            np.testing.assert_allclose(u.reshape(5,-1)[k],delta[~held,0][:,others].mean(1))
            changed = raw.copy()
            changed[:,:,:,k] += 150
            np.testing.assert_array_equal(y[:,k],extended.outcomes(changed,groups,q)[0][:,k])


def test_five_index_training_invariance_and_predictor_order():
    _,x,g,bio,priors = fixture(5)
    held = g==1
    changed = x.copy()
    changed[1:,held,:] += 1000.
    a,b,c = extended.split(x,held,.1,bio)
    d,e,f = extended.split(changed,held,.1,bio)
    for left,right in ((a,d),(b,e),(c[0],f[0])):
        np.testing.assert_array_equal(left,right)
    p = extended.fold(x,g,1,.1,bio,priors)
    shifted = extended.fold(changed,g,1,.1,bio,priors)
    assert p.shape==(held.sum(),5,len(programs.METHODS)) and np.isfinite(p).all()
    np.testing.assert_array_equal(p[:,0],shifted[:,0])
    assert np.max(np.abs(p[:,1:]-shifted[:,1:]))>.01
    named = dict(zip(programs.METHODS,np.moveaxis(p,-1,0),strict=True))
    np.testing.assert_allclose(named[programs.NOMINEE],.5*(named['program_raw']+named['program_transport']))
    np.testing.assert_allclose(named['program_raw'],.25*named['program_ridge']+
                               .375*(named['program_mean']+named['program_median']))
    original_d = a[:,3].reshape(5,-1)
    slope = (original_d*b.reshape(5,-1)).sum(1)/np.maximum((original_d**2).sum(1),1.e-10)
    np.testing.assert_allclose(named['index_slope'],c[:,:,3].T*slope)


@pytest.mark.parametrize('r',[1,4,6])
def test_wrong_indices(r):
    raw,x,g,bio,priors = fixture(r)
    with pytest.raises(ValueError):
        extended.split(x,g==0,.1,bio)
    with pytest.raises(ValueError):
        extended.fold(x,g,0,.1,bio,priors)
    if r!=4:
        with pytest.raises(ValueError):
            extended.outcomes(raw,g,.1)


def test_wrong_shapes():
    raw,x,g,bio,priors = fixture(5)
    for bad in (x[:,:,:2],x[:,:-1]):
        with pytest.raises(ValueError):
            extended.split(bad,g==0,.1,bio)
        with pytest.raises(ValueError):
            extended.fold(bad,g,0,.1,bio,priors)
    with pytest.raises(ValueError):
        extended.fold(x,g,0,.1,bio,(*priors[:4],priors[4][1:]))
    with pytest.raises(ValueError):
        extended.outcomes(raw[:,:1],g,.1)
