"""Synthetic reference budgets, leakage checks and checkpoint replay."""
import gzip
import json

import numpy as np
import pytest
import torch

from scripts import repeat_joint_learning as learning
from scripts import repeat_short_issue as short
from scripts import repeat_split_experts as experts
from test_repeat_short_issue import packet, synthetic_weights


def test_random_checkpoints_match_inherited_forecasts(tmp_path):
    torch.manual_seed(218)
    torch.set_num_threads(1)
    synthetic_weights(tmp_path)
    for mode in ('stable', 'spectrum'):
        path = tmp_path / (mode + '_joint.pt')
        torch.save({k: learning.conditioned(learning.anchored(), paired=k == 'joint').state_dict()
                    for k in ('margins', 'joint')}, path)
        path.with_suffix('.sha256').write_text(experts.digest(path) + '  ' + path.name)
    state = experts.load(tmp_path, tmp_path)
    sample = packet()
    field = experts.predict(state, sample)
    assert tuple(field) == experts.EXPERTS
    assert len(field) == 11
    assert all(v.shape == (768, 6, 64) and v.dtype == np.float32 for v in field.values())
    inherited, _ = short.personalized(short.load_state(tmp_path), sample)
    for name in ('stable_anchored', 'spectrum_anchored', 'contextual', 'marginal'):
        np.testing.assert_array_equal(field[name], inherited[name])
    assert len(state['hashes']) == 8
    for name, sha in state['hashes'].items():
        assert experts.digest(tmp_path/name) == sha
    with pytest.raises(ValueError):
        experts.predict(state, {**sample, 'target': np.ones((768, 6))})
    with pytest.raises(ValueError):
        experts.predict(state, {**sample, 'x': np.ones((128, 7), int)})
    (tmp_path/'stable_pooled.sha256').write_text('tampered')
    with pytest.raises(ValueError):
        experts.load(tmp_path, tmp_path)


def synthetic(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(experts, 'SIZES', {'Newcastle': 1, 'Berlin': 1})
    sample = packet()
    target = np.arange(768 * 6).reshape(768, 6)
    forecasts = {k: np.full((768, 6, 64), i / 16, np.float32)
                 for i, k in enumerate(experts.EXPERTS)}
    def predict(state, observed):
        assert set(observed) == {'x', 'y', 'query'}
        for name in observed:
            np.testing.assert_array_equal(observed[name], sample[name])
        return forecasts
    monkeypatch.setattr(experts, 'predict', predict)
    monkeypatch.setattr(experts, 'load', lambda *args: dict(hashes={'joint.pt': 'abc'}))
    full = {k: np.vstack([sample[k], np.full((112, d), 99)]) for k, d in [('x', 7), ('y', 6)]}
    full['query'] = sample['query']
    monkeypatch.setattr(experts, 'history', lambda path: [('Newcastle', 'Newcastle-1', full, target)])
    monkeypatch.setattr(experts.joint, 'released', lambda *args: [('Berlin', 'Berlin-1', sample, target)])
    losses = experts.joint.errors(np.stack(list(forecasts.values())), target)
    names = [name for name in reversed(experts.EXPERTS) if name not in ('margins', 'stable_joint', 'spectrum_joint')]
    short_scores = losses[[experts.EXPERTS.index(k) for k in names]].T
    site = dict(donors=['Berlin-1'], methods=names, marker_scores=[short_scores.tolist()])
    monkeypatch.setattr(experts.joint, 'report_file', lambda *args: (dict(protocol=215, sites={'Berlin': site}), 'sha'))
    methods = list(experts.joint.METHODS)
    joint_scores = [losses[experts.EXPERTS.index(k)].tolist() if k in forecasts else [0.] * 6 for k in methods]
    report = dict(short='sha', methods=methods, hashes={'joint.pt': 'abc'},
                  sites={'Berlin': dict(reference_draws=1, donors=['Berlin-1'], marker_losses=[joint_scores])})
    path = tmp_path/'results/repeat_joint_transfer.json.gz'
    path.parent.mkdir()
    with gzip.open(path, 'wt') as stream:
        json.dump(report, stream)
    return sample, target, forecasts, site, path


def test_input_prefix_paired_scores_and_immutable_cache(monkeypatch, tmp_path):
    sample, target, forecasts, _, path = synthetic(monkeypatch, tmp_path)
    out = tmp_path/'profiles'
    experts.run(tmp_path, tmp_path, out)
    manifest = json.loads((out/'cache.json').read_bytes())
    assert manifest['methods'] == list(forecasts)
    assert manifest['joint'] == experts.digest(path)
    assert manifest['donors'] == {'Berlin': ['Berlin-1'], 'Newcastle': ['Newcastle-1']}
    for token, sha in manifest['packets'].items():
        source = out/'cache'/(token+'.npz')
        assert experts.digest(source) == sha
        with np.load(source) as p:
            assert set(p.files) == {'x', 'y', 'query', 'target', 'cdf'}
            for name in ('x', 'y', 'query'):
                np.testing.assert_array_equal(p[name], sample[name])
            np.testing.assert_array_equal(p['target'], target)
            np.testing.assert_array_equal(p['cdf'], np.stack(list(forecasts.values())))
    experts.run(tmp_path, tmp_path, out)
    np.savez(source, x=sample['x'])
    changed = experts.digest(source)
    with pytest.raises(ValueError):
        experts.run(tmp_path, tmp_path, out)
    assert experts.digest(source) == changed


@pytest.mark.parametrize('which', ['short', 'joint'])
def test_changed_marker_score_blocks_manifest(monkeypatch, tmp_path, which):
    _, _, _, site, path = synthetic(monkeypatch, tmp_path)
    if which == 'short':
        site['marker_scores'][0][2][0] += .2
    else:
        with gzip.open(path) as stream:
            report = json.load(stream)
        index = report['methods'].index('spectrum_joint')
        report['sites']['Berlin']['marker_losses'][0][index][5] += .2
        with gzip.open(path, 'wt') as stream:
            json.dump(report, stream)
    out = tmp_path/'profiles'
    with pytest.raises((AssertionError, ValueError)):
        experts.run(tmp_path, tmp_path, out)
    assert not (out/'cache.json').exists()


def test_joint_archive_optional_and_publication_is_exclusive(monkeypatch, tmp_path):
    *_, path = synthetic(monkeypatch, tmp_path)
    path.rename(path.with_suffix('.pending'))
    manifest = experts.run(tmp_path, tmp_path, tmp_path/'profiles')
    assert manifest['joint'] is None
    target = tmp_path/'example.json'
    def interrupted(stream):
        stream.write(b'half')
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError):
        experts.publish(target, interrupted)
    assert not target.exists()
    experts.publish(target, lambda stream: stream.write(b'original'))
    with pytest.raises(FileExistsError):
        experts.publish(target, lambda stream: stream.write(b'changed'))
    assert target.read_bytes() == b'original'
