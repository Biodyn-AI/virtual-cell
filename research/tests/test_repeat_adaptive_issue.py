from hashlib import sha256
import json

import numpy as np
import pytest

from scripts import repeat_adaptive_issue as api
from scripts.repeat_adaptive_panel import COLUMNS, EXPERTS


def setup_packets(parent):
    rng = np.random.default_rng(16)
    for folder in ('calibration','final'):
        (parent/folder).mkdir()
    name = 'example'
    ids = np.arange(768).astype(str)
    input_file = parent/'calibration'/(name+'.npz')
    np.savez(input_file,x=np.ones((128,7),int),y=np.ones((128,6),int),query=np.ones((768,7),int),
             reference_ids=np.arange(768,896).astype(str),ids=ids)
    fields = ['other',*EXPERTS[::-1]]
    forecasts = np.sort(rng.random((len(fields),768,6,64),dtype=np.float32),axis=-1)
    np.savez(parent/'final'/(name+'.npz'),ids=ids,cdf=forecasts,source=sha256(input_file.read_bytes()).hexdigest(),names=fields)
    bank = dict(methods=fields,entries={name:sha256(forecasts.tobytes()).hexdigest()})
    fit = dict(experts=list(EXPERTS),fits={k:np.zeros((n or 21,len(EXPERTS))).tolist() for k,n in COLUMNS.items()})
    return name,bank,fit,forecasts[1:].astype(float).mean(0)


def test_issues_only_the_authorized_experts_and_rechecks_output(tmp_path):
    name,bank,fit,expected = setup_packets(tmp_path)
    dest = tmp_path/'saved.npz'
    api.person(tmp_path,name,bank,fit,dest)
    with np.load(dest) as sample:
        assert sample['names'].tolist()==list(COLUMNS)
        for forecast in sample['cdf']:
            np.testing.assert_allclose(forecast,expected,rtol=1.e-7)
        packet = dict(sample)
    api.person(tmp_path,name,bank,fit,dest)
    packet['cdf'][0,0,0] = 0.
    np.savez(dest,**packet)
    with pytest.raises(ValueError):
        api.person(tmp_path,name,bank,fit,dest)


@pytest.mark.parametrize('forbidden',['authorized.json','outcomes'])
def test_release_is_too_late(tmp_path,forbidden):
    (tmp_path/forbidden).touch()
    with pytest.raises(ValueError,match='before'):
        api.unopened(tmp_path)


def test_changed_fit_refused(tmp_path):
    path = tmp_path/'fit.json'
    path.write_text(json.dumps({'experts':list(EXPERTS)}))
    with pytest.raises(ValueError,match='registration'):
        api.read_fit(path,'ffff')
