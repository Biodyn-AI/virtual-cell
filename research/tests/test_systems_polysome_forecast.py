"""Synthetic-only tests for the forecast boundary in study 840."""
import numpy as np
import pytest
from scripts import systems_polysome_forecast as runner
from scripts import systems_polysome_release as release


def group_files(root, extra=False):
    axis = np.arange(10000)
    visible = np.ones((3, len(axis), 3))
    home = root / 'visible'
    home.mkdir()
    contents = dict(axis=axis, visible=visible)
    if extra:
        contents['raw'] = np.zeros(2)
    digest = release.publish_packet(home, 'Curie.npz', contents)
    note = dict(group='curie', lock='lock', synthetic=True, study=838, visible={'Curie.npz':digest})
    pin = release.save(root / 'issued.json', note)
    return home, pin


def test_reject_protected_field_even_with_matching_hash(tmp_path):
    home, pin = group_files(tmp_path, True)
    with pytest.raises(ValueError, match='member'):
        runner.inputs('curie', home, pin, 'lock', True)


def test_wrong_synthetic_mode_and_tamper(tmp_path):
    home, pin = group_files(tmp_path)
    with pytest.raises(ValueError, match='release'):
        runner.inputs('curie', home, pin, 'lock', False)
    with pytest.raises(ValueError, match='release'):
        runner.inputs('curie', home, pin, 'changed', True)
    (home / 'Curie.npz').write_bytes(b'untrusted')
    with pytest.raises(ValueError, match='member'):
        runner.inputs('curie', home, pin, 'lock', True)


def test_issue_without_private_data(tmp_path, monkeypatch):
    home, pin = group_files(tmp_path)
    chrom = np.arange(10000) % 23
    monkeypatch.setattr(runner, 'verify', lambda *args: None)
    monkeypatch.setattr(runner.bank, 'load_reference', lambda: (chrom, None, None))
    monkeypatch.setattr(runner, 'fit', lambda *args: None)
    monkeypatch.setattr(runner, 'predict', lambda axis, v, *args:
                        np.zeros((len(axis), len(v), len(runner.LABELS))))
    args = ('curie', home, pin, tmp_path / 'issued', tmp_path / 'lock.json', 'lock')
    out = runner.issue(*args, synthetic=True)
    note = release.receipt(tmp_path / 'issued/curie/issued.json', out)
    assert note['labels'][:34] == runner.bank.LABELS
    assert 34 < len(set(note['labels'])) == len(note['labels']) <= 46
    assert note['study'] == 840 and note['synthetic'] and note['acquisition'] == pin
    assert note['nominee'] == 'fraction_calibration' and note['nominee'] in note['labels'][34:]
    assert note['axis'] == {'Curie':release.digest(np.arange(10000, dtype='<i8').tobytes())}
    assert sorted(note['files']) == ['Curie_polysome_0.1.npy', 'Curie_polysome_1.0.npy']
    with pytest.raises(ValueError):
        runner.issue(*args, synthetic=True)
