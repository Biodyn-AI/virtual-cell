"""Synthetic-only tests for single-participant deployment and joint issuance."""
from hashlib import sha256
import json

import numpy as np
import pytest
import torch

from scripts import repeat_short_issue as issue
from scripts import repeat_reliability as reliability
from scripts.repeat_limited_learning import Limited
from scripts.repeat_pooled_learning import adapted
from scripts.repeat_sparse_distill import new_model
from scripts.repeat_sparse_learning import Sparse


def packet():
    rng = np.random.default_rng(215)
    return dict(x=rng.poisson(5, (16, 7)), y=rng.poisson(2, (16, 6)),
                query=rng.poisson(3, (768, 7)), ids=np.arange(768), reference_ids=np.arange(768, 784))


def test_reject_other_budgets_overlaps_and_extra_columns(tmp_path):
    path = tmp_path/'sample.npz'
    sample = packet()
    for change in (dict(ids=sample['ids'][::-1]+1), dict(extra=1), dict(y=sample['y'][:-1]),
                   dict(query=sample['query'][:-2]), dict(x=sample['x']-100),
                   dict(x=np.zeros((128,7), int), y=np.zeros((128,6), int))):
        np.savez(path, **{**sample, **change})
        with pytest.raises(ValueError):
            issue.read(path)


def synthetic_weights(folder):
    """Use random model parameters with the same nested checkpoint structure."""
    hashes = {}
    for mode in ('stable', 'spectrum'):
        checkpoints = {
            '': dict(direct=Sparse(), auxiliary=Sparse()),
            '_student': dict(observed=new_model(), distilled=new_model()),
            '_pooled': dict(continued=new_model(), pooled=adapted(new_model())),
            '_limited': dict(relative=Limited(new_model(), anchored=False),
                             anchored=Limited(new_model(), anchored=True)),
        }
        for suffix, nets in checkpoints.items():
            path = folder/(mode+suffix+'.pt')
            torch.save({k:net.state_dict() for k, net in nets.items()}, path)
            digest = hashes[path.stem] = sha256(path.read_bytes()).hexdigest()
            path.with_suffix('.sha256').write_text(digest+'  '+path.name)
    mock = dict.fromkeys(issue.controls.LIMITED, np.zeros((2,6,64), dtype=np.float32))
    _, terms = reliability.design(mock, np.ones((16,13)), np.ones((2,7)))
    deploy = {name:{k:[.01]*6 for k in list(terms)[:size]} for name,size in reliability.SIZES.items()}
    spec = dict(hashes=hashes, names=list(terms), deploy=deploy)
    (folder/'fit.json').write_text(json.dumps(spec))
    return spec


def test_standalone_exact_prediction_and_checkpoint_verification(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(215)
    source, target = tmp_path/'example.npz', tmp_path/'forecast.npz'
    sample = packet()
    np.savez(source, **sample)
    spec = synthetic_weights(tmp_path)
    models = issue.load_state(tmp_path)
    field, learned = issue.personalized(models, sample)
    assert set(field) == set(issue.controls.LIMITED)
    assert list(learned) == ['starting_short', 'stack', 'shape', 'reliability']
    issue.predict(tmp_path, source, target)
    expected = learned['reliability']
    assert expected.dtype == np.float32 and expected.shape == (768, 6, 64)
    assert issue.isolated(tmp_path, source, target, sample['ids'], expected) == sha256(expected.tobytes()).hexdigest()
    with pytest.raises(ValueError):
        issue.isolated(tmp_path, source, target, sample['ids'][::-1], expected)
    with pytest.raises(FileExistsError):
        issue.predict(tmp_path, source, target)
    stale = dict(spec, hashes={**spec['hashes'], 'stable_limited':'0'*64})
    (tmp_path/'fit.json').write_text(json.dumps(stale))
    with pytest.raises(ValueError):
        issue.load_state(tmp_path)
    (tmp_path/'fit.json').write_text(json.dumps(spec))
    (tmp_path/'stable_student.sha256').write_text('tampered')
    with pytest.raises(ValueError):
        issue.load_state(tmp_path)


def test_sealed_banks_require_all_named_forecasts_and_repeat_cli(tmp_path, monkeypatch):
    # The scorer enforces sample size and processing groups. Mock only that check for two tiny sites.
    root = tmp_path
    (root/'calibration').mkdir()
    (root/'weights').mkdir()
    methods = list(issue.METHODS)
    assert len(set(methods)) == len(methods) == 76
    assert methods[-4:] == ['starting_short', 'stack', 'shape', 'reliability']
    monkeypatch.setattr(issue, 'participants',
                        lambda root, site, keys: ([root/'calibration'/(k+'.npz') for k in keys], []))
    monkeypatch.setattr(issue, 'check_design', lambda root:None)
    monkeypatch.setattr(issue, 'load_state', lambda folder:None)
    monkeypatch.setattr(issue.controls.baselines, 'historical_profiles', lambda path:None)
    monkeypatch.setattr(issue.controls.forest, 'fit', lambda path:None)
    monkeypatch.setattr(issue.controls.networks, 'load', lambda path:({},{}))
    zero = np.zeros((768,6,64), dtype=np.float32)
    one = np.ones_like(zero)
    for name, keys in [('traditional', issue.controls.TRADITIONAL),
                       ('historical', issue.controls.HISTORICAL), ('compact', issue.controls.COMPACT)]:
        monkeypatch.setattr(issue.controls, name, lambda m,s,keys=keys:dict.fromkeys(keys, zero))
    monkeypatch.setattr(issue, 'personalized',
                        lambda m,s:(dict.fromkeys(issue.controls.LIMITED, zero), dict.fromkeys(methods[-4:], one)))
    def standalone(argv, check):
        from pathlib import Path
        assert check and argv[-4]=='predict'
        path, target = map(Path, argv[-2:])
        np.savez_compressed(target, ids=sample['ids'], cdf=one, source=sha256(path.read_bytes()).hexdigest(),
                            grid=issue.GRID, inputs=issue.INPUTS, markers=issue.TARGETS)
    monkeypatch.setattr(issue.subprocess, 'run', standalone)
    sample = packet()
    for site in issue.SITES:
        key = site+'-'+'e'*16
        path = root/'calibration'/(key+'.npz')
        np.savez(path, **sample)
        digest = sha256(path.read_bytes()).hexdigest()
        donors = {key:dict(calibration_sha256=digest)}
        (root/(site+'.json')).write_text(json.dumps(dict(donors=donors)))
        for engine in (*issue.controls.PUBLIC,'cytovi'):
            folder = root/'cytovi' if engine=='cytovi' else root/'public'/engine
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder/path.name, ids=sample['ids'], source=digest, cdf=zero)
        issue.issue(root,site)
        bank = json.loads((root/(site+'_bank.json')).read_bytes())
        assert bank['methods']==methods and bank['nominee']=='reliability'
    signed = [p for p in root.glob('*.json')]
    for folder in ('calibration','final','standalone'):
        signed.extend((root/folder).glob('*.npz'))
    def seal():
        manifest = ''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n' for p in signed)
        (root/'issued.sha256').write_text(manifest)
        receipt = dict(stage='issued', release=sha256(manifest.encode()).hexdigest())
        (root/'issued.json').write_text(json.dumps(receipt))
    seal()
    assert set(issue.verify_banks(root))==set(issue.SITES)
    with pytest.raises(ValueError):
        issue.issue(root,site)
    path = root/(site+'_bank.json')
    bank['cli'][key] = 'a'*64
    path.write_text(json.dumps(bank))
    seal()
    with pytest.raises(ValueError):
        issue.verify_banks(root)
