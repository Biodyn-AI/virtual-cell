"""Synthetic panel checks for the conventional, transfer and CytoVI competitors."""
from hashlib import sha256
import importlib.util

import numpy as np
import pytest
from scipy.special import ndtri

from scripts import repeat_surface_baselines as baselines
from scripts import repeat_surface_cytovi as cytovi
from scripts import repeat_surface_transfer as transfer


SPARSE = [0,2,3,4,5,7,10,20,21,22,23,24,25]


def packet(width=7,targets=6,queries=768):
    rng = np.random.default_rng(128)
    x = rng.poisson(4,(128,width))
    y = rng.poisson(x[:,:targets]+1)
    query = rng.poisson(4,(queries,width))
    return dict(x=x,y=y,query=query,ids=np.arange(queries))


def history(tmp_path,n=8200):
    path = tmp_path/'development.npz'
    rng = np.random.default_rng(640)
    original = rng.poisson(7,(n,27))
    np.savez(path,P2_b=original[n//2:],P1_a=original[:n//2],P9=original)
    all_rows = baselines.historical_profiles(path)
    expected = np.vstack([baselines.ranks(c) for c in np.array_split(original,2)])
    np.testing.assert_array_equal(all_rows,expected)
    return all_rows


@pytest.mark.parametrize('width,targets,positions',[(7,6,SPARSE),(20,7,list(range(27)))])
def test_aligned_ranks_and_transfer_regressor_order(tmp_path,width,targets,positions):
    bank = history(tmp_path,700)
    example = packet(width,targets)
    x,y,query = [example[key] for key in ('x','y','query')]
    train,labels,future = transfer.aligned(bank,x,y,query)
    selected = np.random.default_rng(20261214).choice(len(bank),size=640,replace=False)
    subset = bank[selected][:,positions]
    np.testing.assert_array_equal(train[128:,:-1],ndtri(subset[:,:width]))
    np.testing.assert_array_equal(train[:, -1],np.r_[np.ones(128),np.zeros(640)])
    np.testing.assert_array_equal(future[:,-1],1.)
    np.testing.assert_array_equal(labels[:128],y)
    expected = np.take_along_axis(np.sort(y,axis=0),(128*subset[:,width:]).astype(int),axis=0)
    np.testing.assert_array_equal(labels[128:],expected)
    path,dest = tmp_path/'input.npz',tmp_path/'pred.npz'
    np.savez(path,**example)
    calls = []
    def estimator(features,response,queries,assets):
        np.testing.assert_array_equal(features,train)
        np.testing.assert_array_equal(queries,future)
        np.testing.assert_array_equal(response,np.log1p(labels[:,len(calls)].astype(float)))
        calls.append(True)
        return np.full((len(queries),64),len(calls)/10)
    transfer.predict(path,dest,bank,estimator,None)
    with np.load(dest) as saved:
        assert saved['cdf'].shape==(768,targets,64)
        np.testing.assert_allclose(saved['cdf'][0,:,0],np.arange(1,targets+1)/10)
        assert saved['source']==sha256(path.read_bytes()).hexdigest()


def test_sparse_conventional_bank_and_historical_neighbors(tmp_path):
    bank = history(tmp_path)
    sample = packet(queries=9)
    path,dest = tmp_path/'sample.npz',tmp_path/'bank.npz'
    np.savez(path,**sample)
    baselines.issue(path,dest,bank)
    with np.load(dest) as saved:
        cdf,names = saved['cdf'],saved['names'].tolist()
        assert cdf.shape==(33,9,6,64) and cdf.dtype==np.float32
        assert np.isfinite(cdf).all() and cdf.min()>=0 and cdf.max()<=1 and np.diff(cdf).min()>=-1e-6
        np.testing.assert_array_equal(saved['ids'],sample['ids'])
        assert saved['source']==sha256(path.read_bytes()).hexdigest()
    rows = np.random.default_rng(20261214).choice(len(bank),8192,replace=False)
    ranks = baselines.ranks(np.vstack((sample['x'],sample['query'])))[128:]
    y = np.sort(sample['y'],axis=0)
    for k in (32,128):
        indices = np.argsort(((ranks[:,None,:]-bank[rows][:,SPARSE[:7]])**2).sum(2),axis=1)[:,:k]
        quantiles = bank[rows[indices]][:,:,SPARSE[7:]]
        nearest = y[(quantiles*128).astype(int),np.arange(6)]
        expected = (nearest[...,None]<=baselines.GRID[:-1]).mean(1)
        np.testing.assert_array_equal(cdf[names.index(f'transfer_neighbors_{k}')],expected)


def test_sparse_masks_and_incompatible_widths(tmp_path):
    counts = packet()
    x,y,query = [counts[k] for k in ('x','y','query')]
    values,mask,center,scale = cytovi.scaled_panel(x,y,query)
    assert values.shape==mask.shape==(896,13)
    assert mask[:128].all() and mask[:,:7].all() and not mask[128:,7:].any()
    assert not values[128:,7:].any()
    np.testing.assert_allclose(center,np.log1p(y).mean(0))
    np.testing.assert_allclose(scale,np.log1p(y).std(0).clip(.25))
    wrong = np.c_[y,y[:,0]]
    bank = history(tmp_path,700)
    with pytest.raises(ValueError):
        cytovi.scaled_panel(x,wrong,query)
    with pytest.raises(ValueError):
        transfer.aligned(bank,x,wrong,query)
    with pytest.raises(ValueError):
        transfer.aligned(bank[:,:13],x,y,query)


def test_official_sparse_cytovi_restarts_with_six_targets(tmp_path):
    if importlib.util.find_spec('scvi') is None:
        pytest.skip('Optional scvi-tools installation required')
    source,dest = tmp_path/'sparse.npz',tmp_path/'predictions'
    np.savez(source,**packet())
    cytovi.issue(source,dest)
    path = dest/source.name
    with np.load(path) as saved:
        cdf = saved['cdf']
        assert cdf.shape==(768,6,64) and cdf.dtype==np.float32
        assert cdf.std(axis=0).max()>.01 and np.diff(cdf).min()>=0
        assert saved['source']==sha256(source.read_bytes()).hexdigest()
    mtime = path.stat().st_mtime_ns
    cytovi.issue(source,dest)
    assert path.stat().st_mtime_ns==mtime
    np.savez(path,ids=packet()['ids'],source=sha256(source.read_bytes()).hexdigest(),
             cdf=np.zeros((768,7,64),dtype=np.float32))
    with pytest.raises(ValueError):
        cytovi.issue(source,dest)
