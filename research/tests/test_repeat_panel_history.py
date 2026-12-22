"""Small signed stand-ins for the two completed 128-reference releases."""
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import repeat_panel_history as history
from scripts.repeat_adaptive_panel import EXPERTS
from scripts.repeat_panel_holdout import digest
from scripts.repeat_sparse_score import GRID, TARGETS, settings


def release(root, prefix, protocol, pins, *, wrong_marker=False, wrong_replay=False):
    sites = settings(protocol)[0]
    root.mkdir()
    for folder in ('calibration', 'outcomes', 'final'):
        (root / folder).mkdir()
    banks, rows = {}, {}
    names = list(reversed(EXPERTS)) + ([] if protocol == 213 else ['pooled'])
    # Constant forecasts against a zero count have analytically known losses.
    losses = [(1 - i / 8)**2 * np.log1p(GRID[-1]) for i in range(len(names))]
    for site in sites:
        keys = [site + '-b', site + '-a']
        for token in keys:
            np.savez(root / 'calibration' / (token + '.npz'), x=np.ones((128, 7), int),
                     y=np.ones((128, 6), int), query=np.ones((768, 7), int),
                     ids=np.arange(768), reference_ids=np.arange(768, 896))
            for folder in ('outcomes', 'final'):
                (root / folder / (token + '.npz')).touch()
        bank = root / (site + '_bank.json')
        bank.write_text(json.dumps(dict(nominee=prefix, methods=names, entries=dict.fromkeys(keys))))
        banks[site] = digest(bank)
        rows[site] = dict(donors=keys, methods=names[::-1], scores=[losses[::-1]] * 2,
                          marker_scores=[[losses[::-1] for _ in TARGETS] for _ in keys])
    if wrong_marker:
        rows[sites[0]]['marker_scores'][0][3][1] += .01

    def sign(name, files):
        manifest = root / (name + '.sha256')
        manifest.write_text(''.join(f'{digest(p)}  {p.relative_to(root)}\n' for p in files))
        receipt = dict(stage=name, release=digest(manifest))
        (root / (name + '.json')).write_text(json.dumps(receipt))
        return receipt

    issued = sign('issued', [*root.glob('*_bank.json'), *root.glob('calibration/*'), *root.glob('final/*')])
    auth = dict(utc='then', banks=banks)
    (root / 'authorized.json').write_text(json.dumps(auth))
    report = dict(protocol=protocol, nominee=prefix, grid=GRID.tolist(), markers=list(TARGETS),
                  primary_sites=list(sites), sites=rows, authorization=auth, issued=issued)
    path = Path(f'results/repeat_{prefix}_scores.json.gz')
    path.write_bytes(gzip.compress(json.dumps(report).encode()))
    sha = digest(path)
    checks = {k: dict(score_sha256=sha, bank_sha256=v) for k, v in banks.items()}
    replay = dict(score_sha256='wrong' if wrong_replay else sha, protocol=protocol, nominee=prefix, sites=checks)
    (root / 'replay.json').write_text(json.dumps(replay))
    scored = sign('scored', [root / 'replay.json', root / 'authorized.json', *root.glob('outcomes/*')])
    recovery = Path(f'results/repeat_{prefix}_recovery.json')
    recovery.write_text(json.dumps(dict(outputs_sha256={str(path): sha}, authorized_utc='then',
                                        stages=dict(scored=scored, issued=issued))))
    pins[prefix] = digest(recovery)


@pytest.fixture
def archives(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path('results').mkdir()
    pins = {}
    monkeypatch.setattr(history, 'RECOVERY', pins)

    def panel(root, path, bank, *, protocol):
        assert protocol == (213 if root.name == 'sparse' else 214)
        levels = np.arange(len(bank['methods']), dtype=np.float32) / 8
        field = np.broadcast_to(levels[:, None, None, None], (len(levels), 768, 6, 64))
        return field, np.zeros((768, 6), int)

    monkeypatch.setattr(history, 'read_panel', panel)
    return pins


def test_released_sites_donor_order_and_named_experts(archives):
    release(Path('sparse'), 'sparse', 213, archives)
    release(Path('pooled'), 'pooled', 214, archives)
    donors = []
    for site, key, sample, experts, y in history.history(Path('sparse'), Path('pooled')):
        donors.append(key)
        assert tuple(experts) == EXPERTS and experts['sparse'][0, 0, 0] == .5
        assert experts['kumo'].shape == (768, 6, 64) and experts['kumo'].dtype == np.float32
        assert sample['y'].shape == (128, 6) and y.shape == (768, 6)
        assert key.startswith(site + '-')
    assert donors == [s + suffix for s in ('Stanford', 'Berlin', 'Miami', 'Melbourne') for suffix in ('-b', '-a')]
    assert history.scores('pooled')['protocol'] == 214


@pytest.mark.parametrize('bad', ['marker', 'replay', 'outcomes/Stanford-b.npz', 'Stanford_bank.json',
                                  'results/repeat_sparse_recovery.json', 'results/repeat_sparse_scores.json.gz'])
def test_tampering_fails_before_first_yield(archives, bad):
    root = Path('sparse')
    release(root, 'sparse', 213, archives, wrong_marker=bad == 'marker', wrong_replay=bad == 'replay')
    if bad not in ('marker', 'replay'):
        path = Path(bad) if bad.startswith('results/') else root / bad
        path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError):
        next(history.history(root, Path('pooled')))


def test_other_history_is_never_opened():
    with pytest.raises(ValueError):
        history.scores('unreleased')
