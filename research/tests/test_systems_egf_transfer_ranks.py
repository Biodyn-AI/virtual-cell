import numpy as np
import pytest
import torch

from scripts import systems_egf_transfer_ranks as study


def fixture():
    rng = np.random.default_rng(42)
    outer = np.arange(600)>=500
    p = rng.normal(0,.01,(600,9,3))
    bio = rng.normal(size=(600,3))
    y = .2*p[:500,:,0].mean(1)+.9*p[:500,:,2].mean(1)
    return p,bio,outer,y


def test_transfer_recovers_signal_and_is_inductive():
    torch.set_num_threads(1)
    p,bio,outer,y = fixture()
    pred = study.fit(p,bio,outer,y,0)
    assert pred.shape==(6,100) and np.isfinite(pred).all()
    target = .2*p[500:,:,0].mean(1)+.9*p[500:,:,2].mean(1)
    assert abs(pred[0]-target).mean()<.2*abs(pred[1]-target).mean()
    p[-1] += .1
    bio[-1] += 1.
    np.testing.assert_allclose(study.fit(p,bio,outer,y,0)[:,:-1],pred[:,:-1],atol=1.e-8)
    with pytest.raises(ValueError):
        study.fit(p,bio,outer,np.r_[y,1.],0)


def test_no_panel_or_no_context_means_no_access():
    p,bio,outer,y = fixture()
    def features(mode):
        return study.features(p,bio,outer,0,mode)[0]
    own = features('own')
    no_bio = features('no_bio')
    bio *= -1
    np.testing.assert_equal(features('no_bio'),no_bio)
    bio *= -1
    p[:,:,1:] *= -1
    np.testing.assert_equal(features('own'),own)
    assert not np.array_equal(features('no_bio'),no_bio)


def test_field_all_pairs_and_previous_methods():
    labels,spec,g = study.field()
    assert len(labels)==len(spec)==782
    assert len(g['field'])==715 and len(g['historical'])==425 and len(g['controls'])==176
    assert set(g['unrestricted'])==set(g['field'])|set(g['own_pairs'])
    assert len(g['own_pairs'])==66 and len(g['single'])==22


def test_align_excludes_outer_targets_and_misordered_labels():
    folds = np.arange(16)%4
    parts,labels = {},{}
    for k in (1,2,3):
        ids = np.flatnonzero((folds==0)|(folds==k))
        p = np.ones((12,len(ids),3))*k
        p[:,folds[ids]==0] = 50.
        parts['0'+str(k)] = dict(pred=p,ids=ids)
        labels[k] = dict(test=ids[folds[ids]==k],y=np.full(4,k/10))
    ids,bank,y = study.align(folds,0,parts,labels)
    assert bank.shape==(12,9,3) and np.max(bank)==3.
    np.testing.assert_equal(folds[ids]/10,y)
    labels[1]['test'][0] = 0
    with pytest.raises(ValueError):
        study.align(folds,0,parts,labels)
