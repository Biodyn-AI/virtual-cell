"""Family 218 issuance from synthetic counts and randomized neural checkpoints."""
from hashlib import sha256
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts import repeat_reduced_issue as issue
from scripts import repeat_reduced_model as model
from scripts import repeat_reduced_packets as packets
from scripts import repeat_short_issue as short
from test_repeat_short_issue import packet, synthetic_weights


def test_standalone_needs_only_checkpoint_and_packet(tmp_path):
    torch.manual_seed(215)
    weights = tmp_path/'weights'
    weights.mkdir()
    synthetic_weights(weights)
    rng = np.random.default_rng(218)
    fits = {key:rng.normal(size=(size,len(model.EXPERTS))).tolist() for key,size in model.COLUMNS.items()}
    fit = dict(experts=list(model.EXPERTS), fits=fits)
    (weights/'reduced.json').write_text(json.dumps(fit))
    sample = packet()
    path, target = tmp_path/'sample.npz', tmp_path/'forecast.npz'
    np.savez(path, **sample)
    subprocess.run([sys.executable, '-B', '-m', 'scripts.repeat_reduced_issue', 'predict',
                    weights, path, target], check=True)
    # Compare against a separately assembled bank, including the historical transfer methods.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        neural, learned = short.personalized(short.load_state(weights), sample)
        compact, _ = short.controls.networks.load(weights, benchmarks=False)
        small = short.controls.networks.predict(compact, sample, references=16)
        traditional = short.controls.traditional(rng.uniform(size=(8192,27)), sample)
        field = {**traditional, **neural, **learned, **small}
        expected = model.predict(sample['x'], sample['y'], sample['query'], field, fit)['adaptive16']
    finally:
        torch.set_num_threads(threads)
    assert short.isolated(weights, path, target, sample['ids'], expected) == sha256(expected.tobytes()).hexdigest()
    with pytest.raises(FileExistsError):
        issue.predict(weights, path, target)
    np.savez(path, **sample, extra=[1])
    with pytest.raises(ValueError):
        issue.predict(weights, path, tmp_path/'another.npz')


def test_joint_issuance_and_verification(tmp_path, monkeypatch):
    root, sample = tmp_path, packet()
    (root/'weights').mkdir()
    (root/'weights'/'reduced.json').write_text('{}')
    (root/'calibration').mkdir()
    assert issue.METHODS == [*short.METHODS, 'fixed16', 'marker16', 'sparsity16', 'adaptive16']
    assert tuple(issue.SITES) == ('Miami', 'Melbourne')
    monkeypatch.setattr(issue, 'check_design', lambda root:None)
    monkeypatch.setattr(short, 'load_state', lambda folder:None)
    monkeypatch.setattr(short.controls.baselines, 'historical_profiles', lambda path:None)
    monkeypatch.setattr(short.controls.forest, 'fit', lambda path:None)
    monkeypatch.setattr(short.controls.networks, 'load', lambda path:({},{}))
    zero = np.zeros((768,6,64), dtype=np.float32)
    one = np.ones_like(zero)
    for name, keys in [('traditional', short.controls.TRADITIONAL), ('historical', short.controls.HISTORICAL),
                       ('compact', short.controls.COMPACT)]:
        monkeypatch.setattr(short.controls, name, lambda m,s,keys=keys:dict.fromkeys(keys, zero))
    monkeypatch.setattr(short, 'personalized',
                        lambda m,s:(dict.fromkeys(short.controls.LIMITED, zero), dict.fromkeys(short.LEARNED, zero)))
    monkeypatch.setattr(issue, 'adapt', lambda s,f,t:dict.fromkeys(issue.METHODS[-4:], one))

    def standalone(argv, check):
        assert check and argv[3:5] == ['scripts.repeat_reduced_issue', 'predict']
        path, target = argv[-2:]
        np.savez_compressed(target, ids=sample['ids'], cdf=one, source=sha256(path.read_bytes()).hexdigest(),
                            grid=short.GRID, inputs=short.INPUTS, markers=short.TARGETS)

    monkeypatch.setattr(issue.subprocess, 'run', standalone)
    # Limit this unit test to one participant per laboratory.
    def participants(root, site, keys):
        return [root/'calibration'/(k+'.npz') for k in keys], []

    monkeypatch.setattr(issue, 'participants', participants)
    monkeypatch.setattr(packets, 'participants', participants)
    monkeypatch.setattr(packets, 'COUNTS', dict.fromkeys(issue.SITES, 1))
    for site in issue.SITES:
        key = site+'-'+'e'*16
        path = root/'calibration'/(key+'.npz')
        np.savez(path, **sample)
        digest = sha256(path.read_bytes()).hexdigest()
        donors = {key:dict(calibration_sha256=digest)}
        (root/(site+'.json')).write_text(json.dumps(dict(donors=donors)))
        for engine in (*short.controls.PUBLIC, 'cytovi'):
            folder = root/'cytovi' if engine=='cytovi' else root/'public'/engine
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder/path.name, ids=sample['ids'], source=digest, cdf=zero)
        issue.issue(root, site)
        bank = json.loads((root/(site+'_bank.json')).read_bytes())
        assert bank['methods'] == issue.METHODS and bank['nominee'] == 'adaptive16'

    def seal(name, files):
        manifest = ''.join(f'{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n' for p in files)
        (root/(name+'.sha256')).write_text(manifest)
        receipt = dict(stage=name, release=sha256(manifest.encode()).hexdigest())
        (root/(name+'.json')).write_text(json.dumps(receipt))

    signed = [root/(site+'.json') for site in issue.SITES] + list((root/'calibration').glob('*.npz'))
    seal('inputs', signed)
    signed += list(root.glob('*_bank.json')) + list((root/'final').glob('*.npz'))
    seal('issued', signed)
    with pytest.raises(ValueError):
        issue.verify_banks(root)
    signed += list((root/'standalone').glob('*.npz'))
    seal('issued', signed)
    assert set(issue.verify_banks(root)) == set(issue.SITES)
    with pytest.raises(ValueError):
        issue.issue(root, site)
    bank['cli'][key] = 'a'*64
    (root/(site+'_bank.json')).write_text(json.dumps(bank))
    seal('issued', signed)
    with pytest.raises(ValueError):
        issue.verify_banks(root)
