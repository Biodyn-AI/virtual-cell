"""Deployment and the full competition must produce the same CDF."""
from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from scripts import repeat_pooled_fit as fitter
from scripts import repeat_sparse_issue as issue
from scripts.repeat_sparse_learning import Sparse
from scripts.repeat_antigen import MarkerEstimator


def save(path,weights):
    torch.save(weights,path)
    sha = sha256(path.read_bytes()).hexdigest()
    path.with_suffix('.sha256').write_text(sha+'  '+path.name)


def test_pooled_personalized_equals_isolated_without_masked_rivals(tmp_path):
    torch.manual_seed(77)
    net = fitter.new_model
    for mode in ('stable','spectrum'):
        save(tmp_path/(mode+'.pt'),{k:Sparse().state_dict() for k in ('direct','auxiliary')})
        save(tmp_path/(mode+'_student.pt'),{k:net().state_dict() for k in ('observed','distilled')})
        save(tmp_path/(mode+'_marker.pt'),MarkerEstimator(net()).state_dict())
        save(tmp_path/(mode+'_pooled.pt'),dict(continued=net().state_dict(),
                                             pooled=fitter.adapted(net()).state_dict()))
    rng = np.random.default_rng(433)
    sample = dict(x=rng.poisson(5,(128,7)),query=rng.poisson(5,(32,7)),y=rng.poisson(3,(128,6)))
    models,hashes = fitter.load(tmp_path)
    field,base,terms = fitter.design(models,sample)
    deploy = {k:{name:[.01]*6 for name in list(terms)[:n]} for k,n in fitter.DESIGNS.items()}
    prior = deploy['refit']
    spec = dict(hashes=hashes,names=list(terms),methods=[*field,'sparse',*deploy],
                deploy=deploy,prior=prior)
    (tmp_path/'fit.json').write_text(json.dumps(spec))
    full = issue.personalized(issue.load_state(tmp_path,protocol=214),sample,protocol=214)
    assert len(full)==30
    for path in tmp_path.glob('*_marker.pt'):
        path.rename(path.with_suffix('.unused'))
    standalone = issue.load_state(tmp_path,benchmarks=False,protocol=214)
    output = issue.personalized(standalone,sample,protocol=214)
    assert set(output)=={'pooled'}
    np.testing.assert_array_equal(full['pooled'],output['pooled'],strict=True)
    spec['hashes']['stable_pooled'] = 'mismatch'
    (tmp_path/'fit.json').write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        issue.load_state(tmp_path,benchmarks=False,protocol=214)


def test_protocol_and_site_must_match(tmp_path):
    for protocol,site in [(213,'Melbourne'),(214,'Stanford'),(215,'Miami')]:
        with pytest.raises(ValueError):
            issue.issue(tmp_path,site,protocol=protocol)
