"""An isolated participant must reproduce the published sparse forecast."""
from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from scripts import repeat_sparse_issue as issue
from scripts.repeat_sparse_calibration import columns, forecasts
from scripts.repeat_sparse_distill import new_model
from scripts.repeat_sparse_learning import Sparse
from scripts.repeat_sparse_score import CONVENTIONAL


def test_external_probabilities_require_correct_inputs_and_ids(tmp_path):
    path = tmp_path/'mock.npz'
    ids = np.arange(768)
    cdf = np.zeros((768,6,64),np.float32)
    np.savez(path,ids=ids,source='mock',cdf=cdf)
    assert issue.checked(path,'mock',ids,['kumo'])['kumo'].shape==cdf.shape
    for digest,order in [('mock',ids[::-1]),('changed',ids)]:
        with pytest.raises(ValueError):
            issue.checked(path,digest,order,['kumo'])
    cdf[0,0,1] = 1.
    np.savez(path,ids=ids,source='mock',cdf=cdf)
    with pytest.raises(ValueError):
        issue.checked(path,'mock',ids,['kumo'])
    np.savez(path,ids=ids,source='mock',names=['kumo','not_real'],cdf=cdf[None])
    with pytest.raises(ValueError):
        issue.checked(path,'mock',ids,['kumo'])


def test_self_consistent_json_without_cdfs_cannot_authorize(tmp_path):
    (tmp_path/'calibration').mkdir()
    release = []
    for site in ('Stanford','Berlin'):
        donors = {}
        for j in range(15):
            token = site+'-'+str(j).zfill(16)
            path = tmp_path/'calibration'/(token+'.npz')
            path.write_bytes(b'no CDF')
            donors[token] = dict(pool=str(j%2),batch=str(j%2),source_key=token,
                                 calibration_sha256=sha256(path.read_bytes()).hexdigest())
        roster = tmp_path/(site+'.json')
        roster.write_text(json.dumps(dict(site=site,eligible=15,initial=15,donors=donors)))
        names = [*CONVENTIONAL,'mock','sparse']
        hashes = dict.fromkeys(donors,'0'*64)
        packet = tmp_path/(site+'_bank.json')
        packet.write_text(json.dumps(dict(methods=names,nominee='sparse',cli=hashes,entries=hashes)))
        release.extend([roster,packet])
    rows = ''.join(sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in release)
    (tmp_path/'issued.sha256').write_text(rows)
    (tmp_path/'issued.json').write_text(json.dumps(dict(stage='issued',release=sha256(rows.encode()).hexdigest())))
    with pytest.raises(ValueError,match='inventory'):
        issue.verify_banks(tmp_path)
    assert not (tmp_path/'authorized.json').exists()


def test_reference_and_query_names_are_disjoint(tmp_path):
    ids = np.arange(768)
    path = tmp_path/'packet.npz'
    values = dict(x=np.ones((128,7),int),query=np.ones((768,7),int),y=np.ones((128,6),int))
    np.savez(path,ids=ids,reference_ids=ids[:128],**values)
    with pytest.raises(ValueError):
        issue.read(path)
    np.savez(path,ids=ids,reference_ids=ids[:128]+768,**values)
    sample = issue.read(path)
    assert sample['query'].shape==(768,7)
    np.savez(path,ids=ids,reference_ids=ids[:128]+768,other=np.ones(1),**values)
    with pytest.raises(ValueError):
        issue.read(path)


def test_standalone_skips_benchmark_weights_and_is_exactly_equal(tmp_path):
    rng = np.random.default_rng(42)
    sample = dict(x=rng.poisson(5,(128,7)),query=rng.poisson(5,(21,7)),y=rng.poisson(3,(128,6)))
    hashes = {}
    for mode in ('stable','spectrum'):
        for suffix,model,names in [('',Sparse,['direct','auxiliary']),
                                   ('_student',new_model,['observed','distilled'])]:
            path = tmp_path/(mode+suffix+'.pt')
            torch.save({k:model().state_dict() for k in names},path)
            sha = hashes[path.stem] = sha256(path.read_bytes()).hexdigest()
            path.with_suffix('.sha256').write_text(sha+'  '+path.name)
    hashes.update(stable_marker='unused',spectrum_marker='unused')
    compact = issue.networks(tmp_path,benchmarks=False)[0]
    with_controls = (dict(compact[0],stable_masked=new_model(),spectrum_masked=new_model()),compact[1])
    field,ref,errors = forecasts(with_controls,sample)
    _,terms = columns(field,sample,ref,errors)
    spec = dict(hashes=hashes,names=list(terms),methods=[*field,'sparse'],
                deploy={k:[.01]*6 for k in terms})
    (tmp_path/'fit.json').write_text(json.dumps(spec))
    expected = issue.personalized((with_controls,spec),sample)['sparse']
    state = issue.load_state(tmp_path,benchmarks=False)
    actual = issue.personalized(state,sample)['sparse']
    np.testing.assert_array_equal(expected,actual,strict=True)
