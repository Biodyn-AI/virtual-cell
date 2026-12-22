"""Synthetic checks of study 871 donor-only messages and the masked attention model."""
import numpy as np
import pytest
import torch
from scipy import sparse

from vhcell import systems_egf_ontology as model
from scripts import systems_egf_ontology as issue


def example():
    rng = np.random.default_rng(855)
    train = np.arange(60)<40
    blocks = [rng.normal(size=(60,k)).astype(np.float32) for k in (3,7,10,8)]
    layers = [sparse.csr_matrix(rng.integers(0,2,size=(60,14),dtype=np.int8)) for _ in range(3)]
    y = rng.normal(0,.1,size=(60,11))
    y[~train] = np.nan
    y[:8,5] = np.nan
    return blocks,layers,train,y


def test_signed_role_shrinkage_and_clock_specific_support():
    target = sparse.csr_matrix([[1,0],[-1,0],[0,0]],dtype=np.float32)
    source = sparse.csr_matrix([[1,0],[-1,0],[1,1]],dtype=np.float32)
    y = np.array([[1.,np.nan],[3.,5.],[0.,3.]],np.float32)
    got = model.aggregate(target,source,y,2,99)
    np.testing.assert_allclose(got[0],[-2/9,-2/8,-2/3,-2/np.sqrt(8)],rtol=1.e-6)
    np.testing.assert_allclose(got[1],-got[0])
    assert not got[2].any()


def test_excluded_rows_never_donate_and_no_missing_test_signal():
    blocks,layers,train,y = example()
    a = model.messages(layers,blocks,y,train)
    assert a.shape==(20,9,22) and np.isfinite(a).all()
    for x in blocks:
        x[-1] += 500.
    for layer in layers:
        layer.data[layer.indptr[-2]:] = -1
    b = model.messages(layers,blocks,y,train)
    np.testing.assert_allclose(a[:-1],b[:-1],atol=1.e-6)
    y[-1,4] = 0.
    with pytest.raises(ValueError):
        model.messages(layers,blocks,y,train)


def test_one_pair_per_independent_inner_query():
    fold = np.repeat(np.arange(4),3)
    parts,labels = {},{}
    for k in (0,1,3):
        ids = np.flatnonzero(np.isin(fold,[k,2]))
        key = ''.join(sorted(str(k)+'2'))
        parts[key] = dict(ids=ids,messages=np.full((6,9,22),k,np.float32))
        labels[k] = [dict(test=np.flatnonzero(fold==k),y=np.full(3,k/10.)) for _ in range(3)]
    y = np.zeros((12,11))
    y[fold==2] = np.nan
    x,t = issue.examples(fold,2,parts,labels,np.full((3,9,22),9,np.float32),y)
    np.testing.assert_array_equal(x[:,0,0],np.where(fold==2,9,fold))
    np.testing.assert_allclose(t[fold!=2,-1],fold[fold!=2]/10.)
    assert np.isnan(t[fold==2]).all()
    labels[3][0]['test'][0] = 6
    with pytest.raises(ValueError):
        issue.examples(fold,2,parts,labels,np.zeros((3,9,22)),y)


def test_no_map_no_sign_no_context_and_no_history_remove_their_information():
    torch.set_num_threads(1)
    rng = np.random.default_rng(55)
    blocks,_,train,y = example()
    p = rng.uniform(.01,.99,size=60)
    x = rng.normal(size=(60,9,22)).astype(np.float32)
    for mode in model.NAMES:
        def fit(queries,labels):
            return model.estimate(mode,blocks,p,queries,labels,train,seeds=(6,),epochs=2)
        result = fit(x,y)
        assert result.shape==(20,3) and np.isfinite(result).all() and (abs(result)<=1).all()
        changed,labels = x.copy(),y.copy()
        if mode=='no_history':
            changed[:,:,:8] += 77
            changed[:,:,11:19] += 99
            labels[:,:8] *= -12
        if mode=='no_map':
            changed[:,:6] *= -10
        if mode=='no_sign':
            changed[:,3:6] += 17
        if mode=='no_context':
            changed *= -100
        np.testing.assert_array_equal(fit(changed,labels),result)
    with pytest.raises(ValueError):
        model.estimate('ontology',blocks,p,x,np.nan_to_num(y),train,seeds=(6,),epochs=1)


def test_join_rejects_repeated_or_moved_queries():
    fold = np.tile([0,1,2,3],4)
    parts = {str(k):dict(ids=np.flatnonzero(fold==k),
                         pred=np.full((len(model.NAMES),4,3),k/4.)) for k in range(4)}
    np.testing.assert_array_equal(issue.merge(fold,parts)[0,:,0],fold/4.)
    parts['1']['ids'][2] = 7
    with pytest.raises(ValueError):
        issue.merge(fold,parts)


def test_forecast_receipt_guard_rejects_changed_messages(tmp_path):
    import json
    folder = tmp_path/'fold01'
    folder.mkdir()
    fold = np.repeat(np.arange(4),5)
    packet = folder/'messages.npz'
    m = np.zeros((10,9,22),np.float32)
    np.savez(packet,series=issue.old.SERIES,fold=fold,ids=np.arange(10),messages=m)
    note = dict(study=871,plan=issue.PLAN,prior=issue.REFERENCE,key='01',
                context=issue.old.CONTEXT,rank=issue.old.RANK,normal=issue.NORMAL,
                files={packet.name:issue.digest(packet)},inputs={},code={},shape=list(m.shape))
    receipt = folder/'issued.json'
    receipt.write_text(json.dumps(note))
    pin = issue.digest(receipt)
    assert issue.restore(tmp_path,'01',pin,{})['messages'].shape==(10,9,22)
    packet.write_bytes(b'changed')
    with pytest.raises(ValueError):
        issue.restore(tmp_path,'01',pin,{})


def test_sequencing_context_cannot_change_rank_channels():
    blocks,layers,train,y = example()
    a = model.messages(layers,blocks,y,train)
    y[train,:8] *= -19.
    b = model.messages(layers,blocks,y,train)
    np.testing.assert_array_equal(model.inputs('no_history',a),model.inputs('no_history',b))
