import hashlib

import numpy as np
import pytest

from scripts import systems_cd4_sources as sources


def synthetic_bank(tmp_path, monkeypatch, shift=0):
    # Seven and nine owners, with extra blocks interleaved after the first.
    owners = np.r_[np.arange(16), 0, 7, 0, 9]
    mass = np.r_[np.arange(1,8)/56, np.arange(1,10)/90]
    weights = mass[owners]/np.bincount(owners)[owners]
    row = np.arange(len(owners)*256).reshape(-1,256)
    x = row[:,:,None] * np.arange(1,6)
    y = row[:,:,None] * np.arange(6,12)
    y[:,:,0] += shift
    y[:,:,2:] += 100*shift
    path = tmp_path/'training.npz'
    np.savez(path, x=x, y=y, owners=owners, mass=mass, weights=weights,
             source=np.where(owners<7,'A','B'))
    monkeypatch.setattr(sources,'BANK',path)
    monkeypatch.setattr(sources,'PIN',hashlib.sha256(path.read_bytes()).hexdigest())
    return sources.load()


def test_projection_and_excluded_labels(tmp_path,monkeypatch):
    bank = synthetic_bank(tmp_path,monkeypatch)
    assert list(map(len,bank)) == [7,9]
    x,y,mass = bank[0][0]
    assert x.shape==(3,256,6) and y.shape==(3,256) and mass==pytest.approx(1/56)
    np.testing.assert_equal(x[0,0],np.zeros(6))
    np.testing.assert_equal(x[:,1,0],[1,16*256+1,18*256+1])
    np.testing.assert_equal(x[0,2],[2,4,6,8,10,14])
    np.testing.assert_equal(y,6*x[:,:,0])
    shifted = synthetic_bank(tmp_path,monkeypatch,shift=900)
    for group,other in zip(bank,shifted,strict=True):
        assert sum(person[2] for person in group)==pytest.approx(.5)
        for (x,y,w),(u,v,z) in zip(group,other,strict=True):
            np.testing.assert_equal(u,x)
            np.testing.assert_equal(v,y+900)
            assert w==z


def test_reject_tampering_before_decode(tmp_path,monkeypatch):
    synthetic_bank(tmp_path,monkeypatch)
    sources.BANK.write_bytes(b'wrong input')
    with pytest.raises(ValueError,match='SHA'):
        sources.load()


def test_sample_matches_independent_draw_and_retains_all_cells(tmp_path,monkeypatch):
    bank = synthetic_bank(tmp_path,monkeypatch)
    actual = np.random.default_rng(42)
    expected = np.random.default_rng(42)
    for size in (6,2,6,4):
        x,y = sources.draw(actual,bank,size=size)
        assert x.dtype==y.dtype==np.float32
        assert x.shape==(size,256,6) and y.shape==(size,256)
        group = bank[expected.integers(2)]
        weights = np.arange(1,len(group)+1,dtype=float)
        indices = expected.choice(len(group),size,replace=False,p=weights/weights.sum())
        for i,j in enumerate(indices):
            visible,cd4,_ = group[j]
            block = expected.integers(len(cd4))
            order = expected.permutation(256)
            np.testing.assert_equal(x[i],visible[block,order])
            np.testing.assert_equal(y[i],cd4[block,order])
            assert len(np.unique(x[i,:,0]))==256
        np.testing.assert_equal(y,x[:,:,0]*6)
    with pytest.raises(ValueError):
        sources.draw(actual,bank,size=10)
