"""Synthetic metadata only, with no real sample or participant codes."""
import hashlib
import json

import h5py
import numpy as np
import pytest

from scripts import repeat_reserve_keys as reserve


def fixture():
    initial = [f'MH{i:07}' for i in range(50)] + [f'newcastle{i:02}' for i in range(6)]
    eligible = {key:f'C-{i:04}' for i,key in enumerate(initial)}
    repeats = [(f'C-{i:04}',f'MH{100+i:07}') for i in range(4)]
    excluded = [(f'IVLPS-{i//2}',f'MH{110+i:07}') for i in range(12)]
    pairs = [(person,key) for key,person in eligible.items()] + repeats + excluded
    initial.extend(key for _,key in excluded)
    return eligible,pairs,set(initial)


def test_source_projection_reads_only_identifier_attributes():
    record = dict(type='Characteristics Table',attributes=[
        dict(name='sequence pool',value='S'),dict(name='individual',value='P'),
        dict(name='unrelated',value='ignore')])
    assert list(reserve.pairs({'sections':[[record]]})) == [('P','S')]


def test_exclude_repeat_and_lps_and_verify_exact_bytes(tmp_path,monkeypatch):
    eligible,pairs,initial = fixture()
    assert reserve.select(pairs,initial)==eligible
    path = tmp_path/'synthetic.json'
    path.write_text(json.dumps(eligible))
    monkeypatch.setattr(reserve,'KEYS_SHA256',hashlib.sha256(path.read_bytes()).hexdigest())
    assert reserve.load_keys(path)==eligible
    path.write_text(json.dumps(dict(zip(eligible,reversed(list(eligible.values()))))))
    with pytest.raises(ValueError):
        reserve.load_keys(path)
    with pytest.raises(ValueError):
        reserve.select(pairs+[pairs[0]],initial)
    with pytest.raises(ValueError):
        reserve.select(pairs[1:],initial)
    pairs[0]=(pairs[1][0],pairs[0][1])
    with pytest.raises(ValueError):
        reserve.select(pairs,initial)


def test_atlas_uses_only_site_sample_and_repeat_flags(tmp_path):
    path = tmp_path/'synthetic.h5ad'
    with h5py.File(path,'w') as archive:
        group = archive.create_group('obs')
        for field,values in {'Site':['Ncl','Ncl','Ncl','other'],
                             'sample_id':['x','x','y','z'],
                             'Resample':['Initial','Initial','Resample','Initial']}.items():
            categories,indices = np.unique(np.array(values,dtype='S'), return_inverse=True)
            group[field] = indices
            group['__categories/'+field] = categories
    assert reserve.initial_samples(path)=={'x'}
