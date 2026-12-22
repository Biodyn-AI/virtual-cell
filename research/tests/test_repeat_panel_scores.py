import numpy as np
import pytest
from scripts.repeat_panel_scores import compare, load_forecast
from scripts.repeat_panel_replay import verify


def test_reselection_is_paired_with_new_seed_and_all_fixed_contrasts():
    scores = np.array([[.4, .45, .35],[.5, .3, .36],[.35, .29, .33]])
    methods = ['a', 'b', 'nominee']
    stats = compare(scores, methods, 256, True)
    verify(scores, methods, stats, 256)
    assert stats['seed'] == 210 and stats['serial_alpha'] == .05/(210*211)
    assert set(stats['every_fixed_rival']) == {'a','b'}


def test_bank_changes_fail_before_scoring(tmp_path):
    import hashlib
    name = 'NIH-test'
    names = ['a', 'b', 'nominee']
    (tmp_path/'calibration').mkdir()
    (tmp_path/'final').mkdir()
    ids = np.arange(768)
    sample = tmp_path/'calibration'/(name+'.npz')
    np.savez(sample, ids=ids)
    values = np.ones((3,768,7,64), dtype=np.float32)
    bank = dict(methods=names, entries={name:hashlib.sha256(values.tobytes()).hexdigest()})
    dest = tmp_path/'final'/sample.name
    np.savez(dest, names=names, cdf=values, ids=ids, source=hashlib.sha256(sample.read_bytes()).hexdigest())
    np.testing.assert_array_equal(load_forecast(tmp_path, sample, bank)[1], values)
    bank['entries'][name] = '0'*64
    with pytest.raises(ValueError):
        load_forecast(tmp_path, sample, bank)
