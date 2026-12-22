import hashlib
import json

import h5py
import numpy as np
import pytest

from scripts.repeat_reserve_packets import authorize, mgb_metadata, check_design


def category(group,name,values):
    labels,codes = np.unique(values,return_inverse=True)
    group[name+'/categories'] = labels.astype('S')
    group[name+'/codes'] = codes


def test_select_measured_initial_only(tmp_path):
    with h5py.File(tmp_path/'obs.h5','w') as obs:
        obs['has_adt'] = np.array([True,False,True,True])
        category(obs,'adt_status',['measured','hashtag_only','measured','measured'])
        category(obs,'time_point',['D0','D0','D7','D0'])
        category(obs,'donor',['1','2','1','1'])
        category(obs,'sample_id',['1_D0','2_D0','1_D7','1_D0'])
        category(obs,'batch',['batch1','batch2','batch3','batch3a'])
        rows,keys = mgb_metadata(obs)
        assert list(rows)==[0,3]
        assert keys==[('1','1_D0','batch1'),('1','1_D0','batch3a')]
        obs['has_adt'][1] = True
        with pytest.raises(ValueError):
            mgb_metadata(obs)


def test_require_signed_design_and_both_authorized_banks(tmp_path):
    with pytest.raises(FileNotFoundError):
        check_design(tmp_path)
    auth = {'banks':{}}
    for site in ('Newcastle','MGB'):
        packet = json.dumps({'entries':{},'nominee':'population'}).encode()
        (tmp_path/(site+'_bank.json')).write_bytes(packet)
        auth['banks'][site] = hashlib.sha256(packet).hexdigest()
    (tmp_path/'authorized.json').write_text(json.dumps(auth))
    with pytest.raises((ValueError,FileNotFoundError)):
        authorize(tmp_path)
    (tmp_path/'Newcastle_bank.json').write_text('{}')
    with pytest.raises(ValueError):
        authorize(tmp_path)
